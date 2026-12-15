"""Speech-to-text for the copilot: OpenAI Whisper with a local fallback.

Tiers, in order:
  1. OpenAI whisper-1
  2. OpenAI gpt-4o-mini-transcribe
  3. Local faster-whisper (base.en, int8 on CPU) — no API, no billing,
     so a demo recording can never die on a 429.

The local model (~145 MB) downloads from Hugging Face on first use; call
warm_up() once online to cache it for offline runs.
"""

from __future__ import annotations

import io

_LOCAL_MODEL = None
_LOCAL_MODEL_NAME = "base.en"


def _local_model():
    global _LOCAL_MODEL
    if _LOCAL_MODEL is None:
        from faster_whisper import WhisperModel

        _LOCAL_MODEL = WhisperModel(_LOCAL_MODEL_NAME, device="cpu", compute_type="int8")
    return _LOCAL_MODEL


def _transcribe_local(audio_bytes: bytes) -> str:
    segments, _info = _local_model().transcribe(io.BytesIO(audio_bytes), language="en")
    return " ".join(s.text.strip() for s in segments).strip()


def _transcribe_openai(audio_bytes: bytes) -> str:
    from openai import OpenAI

    payload = ("question.wav", audio_bytes, "audio/wav")
    client = OpenAI()
    last_error = None
    for model in ("whisper-1", "gpt-4o-mini-transcribe"):
        try:
            result = client.audio.transcriptions.create(model=model, file=payload)
            return (result.text or "").strip()
        except Exception as exc:  # noqa: BLE001 - fall through to the next tier
            last_error = exc
    raise last_error


def transcribe(audio_bytes: bytes) -> tuple[str, str]:
    """Return (text, engine): engine is 'openai' or 'local'."""
    try:
        return _transcribe_openai(audio_bytes), "openai"
    except Exception:
        return _transcribe_local(audio_bytes), "local"


def warm_up() -> None:
    """Download/cache the local model so later runs work offline."""
    _local_model()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) > 1:
        text, engine = transcribe(Path(sys.argv[1]).read_bytes())
        print(f"[{engine}] {text}")
    else:
        warm_up()
        print(f"local model '{_LOCAL_MODEL_NAME}' cached")
