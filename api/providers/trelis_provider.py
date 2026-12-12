import io
import os
import time
from typing import Optional

import requests
import soundfile as sf

from . import APIProvider, PermanentError, register

# Trelis Speech API: POST /v1/audio/transcriptions. The multi-speaker model runs as an asynchronous batch job on whole
# recordings of up to four hours, so nothing is chunked here. One request does three things:
#   1. POST /v1/uploads returns a presigned URL, and the recording is PUT there as 16 kHz mono FLAC.
#   2. POST /v1/audio/transcriptions with the upload_id starts the job (HTTP 202).
#   3. GET /v1/jobs/{job_id} is polled until the job completes, then the transcript.json artifact is read.
# The transcript is a list of speaker turns with recording-wide speaker tags. The Open ASR Leaderboard scores words only,
# so the turns are joined in time order and the speaker tags are dropped.
# The transcription mode is the only option, set with --prompt: "verbatim" (the default, and the API's default) keeps
# fillers and repetitions; "clean" (include_fillers=false) omits verbal fillers and accidental repetitions.
# run_api.sh passes TRELIS_API_URL even when unset (as ""), so an empty value means the default.
BASE_URL = (os.getenv("TRELIS_API_URL") or "https://api.trelis.com").rstrip("/")
SR = 16000
POLL_S = 5
JOB_TIMEOUT_S = 4 * 3600

VARIANT_MODELS = {
    "streaming": "streaming-transcription-1",
    "streaming-transcription-1": "streaming-transcription-1",
    "batch": "single-speaker-transcription-1",
    "single-speaker-transcription-1": "single-speaker-transcription-1",
    "multispeaker": "multispeaker-transcription-1",
    "multispeaker-transcription-1": "multispeaker-transcription-1",
    "tara": "tara-1",
    "tara-1": "tara-1",
}
MODES = {None: "true", "": "true", "verbatim": "true", "clean": "false"}


def _check(resp, what):
    if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
        # Bad key, no credit, unknown model or undecodable audio: retrying cannot help.
        raise PermanentError(f"Trelis {what} returned HTTP {resp.status_code}: {resp.text[:300]}")
    resp.raise_for_status()  # 408 / 429 / 5xx: transcribe_with_retry() retries
    return resp


@register("trelis")
class TrelisProvider(APIProvider):
    def transcribe(
        self,
        model_variant: str,
        audio_file_path: Optional[str],
        sample: dict,
        use_url: bool = False,
        language: str = "en",
        prompt: Optional[str] = None,
    ) -> str:
        api_key = os.getenv("TRELIS_API_KEY")
        if not api_key:
            raise PermanentError("TRELIS_API_KEY environment variable not set")
        if model_variant not in VARIANT_MODELS:
            raise PermanentError(
                f"Unknown Trelis model 'trelis/{model_variant}'. Known: " + ", ".join(f"trelis/{m}" for m in VARIANT_MODELS)
            )
        if prompt not in MODES:
            raise PermanentError(f"Unknown Trelis transcription mode {prompt!r}. Known: verbatim, clean")
        headers = {"Authorization": f"Bearer {api_key}"}

        if use_url:
            raw = requests.get(sample["row"]["audio"][0]["src"], timeout=300)
            raw.raise_for_status()
            audio, sr = sf.read(io.BytesIO(raw.content), dtype="float32", always_2d=True)
        else:
            audio, sr = sf.read(audio_file_path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != SR:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        flac = io.BytesIO()
        sf.write(flac, audio, SR, format="FLAC")
        payload = flac.getvalue()

        upload = _check(
            requests.post(
                f"{BASE_URL}/v1/uploads",
                headers=headers,
                json={"filename": "audio.flac", "content_type": "audio/flac", "size_bytes": len(payload)},
                timeout=60,
            ),
            "upload request",
        ).json()
        _check(
            requests.request(upload.get("method", "PUT"), upload["upload_url"], headers=upload["headers"], data=payload, timeout=900),
            "audio upload",
        )
        job = _check(
            requests.post(
                f"{BASE_URL}/v1/audio/transcriptions",
                headers=headers,
                data={
                    "model": VARIANT_MODELS[model_variant],
                    "language": language or "en",
                    "include_fillers": MODES[prompt],
                    "upload_id": upload["upload_id"],
                },
                timeout=300,
            ),
            "transcription request",
        ).json()

        # Short-form clips (<= 28 s) on single-speaker and streaming models return synchronously (HTTP 200).
        if isinstance(job.get("text"), str):
            return job["text"].strip()

        deadline = time.monotonic() + JOB_TIMEOUT_S
        while job.get("status") in ("queued", "running"):
            if time.monotonic() > deadline:
                raise PermanentError(f"Trelis job {job.get('job_id')} did not finish within {JOB_TIMEOUT_S // 3600} hours")
            time.sleep(POLL_S)
            job = _check(requests.get(f"{BASE_URL}/v1/jobs/{job['job_id']}", headers=headers, timeout=60), "job status").json()
        if job.get("status") != "completed":
            raise RuntimeError(f"Trelis job {job.get('job_id')} ended with status {job.get('status')!r}: {job.get('error')}")

        artifact = next((a for a in job.get("artifacts", []) if a.get("name") == "transcript.json"), None)
        if artifact is None:
            raise RuntimeError(f"Trelis job {job.get('job_id')} has no transcript.json artifact")
        transcript = _check(requests.get(artifact["api_url"], headers=headers, timeout=300), "transcript download").json()
        if isinstance(transcript.get("text"), str):  # single-speaker models return the full text
            return transcript["text"].strip()
        turns = sorted(transcript.get("turns", []), key=lambda turn: turn.get("start_s", 0.0))
        return " ".join(turn["text"].strip() for turn in turns if turn.get("text", "").strip())
