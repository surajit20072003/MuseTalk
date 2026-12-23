"""Voice step: text clean-up, optional translation, then Sarvam or the VoxCPM API. Uses no MuseTalk GPU."""
import re
import shutil
import time
from pathlib import Path

import requests

import config
import translator
from sarvam_tts import SarvamTTS
from text_normalization import latex_to_speech

ENGINES = ("voxcpm", "sarvam", "sarvam_v4")
LANGUAGES = ["english", "hindi", "kannada", "tamil", "telugu", "bengali",
             "marathi", "gujarati", "malayalam", "punjabi", "odia"]
VOXCPM_LANGUAGES = ["english", "hindi"]  # VoxCPM2 lists no other Indian language
EMOTIONS = ["neutral", "hook", "explain", "key_term", "encourage", "excited", "quiz_question",
            "quiz_correct", "quiz_wrong", "empathetic", "summary", "cinematic", "recap_close"]


def catalogue() -> dict:
    return {
        "engines": [
            {"id": "voxcpm", "name": "VoxCPM (clones the avatar's voice)", "languages": VOXCPM_LANGUAGES,
             "available": bool(config.VOXCPM_API_KEY)},
            {"id": "sarvam", "name": "Sarvam Bulbul v3", "languages": LANGUAGES,
             "available": bool(config.SARVAM_API_KEY)},
            {"id": "sarvam_v4", "name": "Sarvam Bulbul v4 Flash", "languages": LANGUAGES,
             "available": bool(config.SARVAM_API_KEY)},
        ],
        "languages": LANGUAGES,
        "emotions": EMOTIONS,
        "sarvam": {"v3": SarvamTTS.SPEAKERS, "v4": SarvamTTS.V4_SPEAKERS, "v4_defaults": SarvamTTS.V4_DEFAULTS},
        "voxcpm_steps": config.VOXCPM_STEPS,
        "translation_available": bool(config.OPENROUTER_API_KEY),
    }


def validate(engine: str, language: str, voice: str, emotion: str) -> str:
    """Return the voice to use, or raise ValueError. A wrong name is an error, never silently replaced."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}")
    if language not in LANGUAGES:
        raise ValueError(f"Unknown language {language!r}")
    if engine == "voxcpm":
        if language not in VOXCPM_LANGUAGES:
            raise ValueError("VoxCPM supports English and Hindi here; choose a Sarvam engine")
        if emotion not in EMOTIONS:
            raise ValueError(f"Unknown emotion {emotion!r}")
        if not config.VOXCPM_API_KEY:
            raise ValueError("VOXCPM_API_KEY is not set in dashboard/.env")
        return ""
    if not config.SARVAM_API_KEY:
        raise ValueError("SARVAM_API_KEY is not set in dashboard/.env")
    if engine == "sarvam":
        voice = voice or SarvamTTS.DEFAULT_SPEAKER
        if voice not in SarvamTTS.SPEAKERS:
            raise ValueError(f"{voice!r} is not a Sarvam v3 voice")
    else:
        voice = voice or SarvamTTS.V4_DEFAULTS.get(language, "ritu_en_edtech")
        if voice not in SarvamTTS.V4_SPEAKERS:
            raise ValueError(f"{voice!r} is not a Sarvam v4 Flash voice")
    return voice


def prepare_text(text: str, language: str, translate: bool) -> str:
    text = " ".join(text.split())
    if language == "english":
        return latex_to_speech(text)
    # Translate only text that is mostly Latin script; text already in the target language stays as typed.
    letters = [c for c in text if c.isalpha()]
    latin = sum(1 for c in letters if re.match(r"[A-Za-z]", c))
    if translate and letters and latin / len(letters) > 0.6:
        return translator.translate(text, language)
    return text


def synthesize(job_id: str, engine: str, text: str, language: str, voice: str,
               emotion: str, steps: int, ref_audio: Path, progress) -> Path:
    """Write the speech WAV to AUDIO_DIR/<job_id>.wav and return that path."""
    target = config.AUDIO_DIR / f"{job_id}.wav"
    if engine == "voxcpm":
        _voxcpm(target, text, language, emotion, steps, ref_audio, progress)
    else:
        progress("Generating speech with Sarvam...")
        part_dir = config.WORK_DIR / f"{job_id}_voice"
        try:
            path = SarvamTTS(config.SARVAM_API_KEY).generate(
                text, language=language, speaker=voice, task_id=job_id, output_dir=str(part_dir),
                model=SarvamTTS.MODEL_V4 if engine == "sarvam_v4" else None,
            )
            shutil.move(path, target)
        finally:
            shutil.rmtree(part_dir, ignore_errors=True)
    if not target.is_file() or target.stat().st_size < 1000:
        raise RuntimeError("The voice engine returned no usable audio")
    return target


def _voxcpm(target: Path, text: str, language: str, emotion: str, steps: int, ref_audio: Path, progress):
    # VoxCPM silently uses its default voice when the reference is missing, so check here.
    if not ref_audio.is_file():
        raise RuntimeError(f"Avatar reference audio is missing: {ref_audio.name}")
    headers = {"X-API-Key": config.VOXCPM_API_KEY}
    body = {"text": text, "emotion": emotion, "language": language,
            "reference_audio": str(ref_audio.resolve()), "inference_timesteps": steps}
    error = "unknown error"
    for attempt in range(2):
        resp = requests.post(f"{config.VOXCPM_URL}/generate", json=body, headers=headers, timeout=30)
        resp.raise_for_status()
        remote_id = resp.json()["job_id"]
        deadline = time.time() + 1800
        while time.time() < deadline:
            time.sleep(2)
            status = requests.get(f"{config.VOXCPM_URL}/status/{remote_id}", headers=headers, timeout=30)
            status.raise_for_status()
            state = status.json()
            if state["status"] == "completed":
                audio = requests.get(f"{config.VOXCPM_URL}/download/{remote_id}", headers=headers, timeout=300)
                audio.raise_for_status()
                target.write_bytes(audio.content)
                return
            if state["status"] == "failed":
                error = state.get("error") or error
                break
            gpu = state.get("gpu_id")
            progress(f"VoxCPM {state['status']}" + (f" on GPU {gpu}" if gpu not in (None, "") else "")
                     + f" ({steps} steps)")
        else:
            raise RuntimeError("VoxCPM did not finish within 30 minutes")
        if "out of memory" not in error.lower() or attempt:
            break
        progress("VoxCPM ran out of GPU memory, retrying in 30 s...")
        time.sleep(30)
    raise RuntimeError(f"VoxCPM failed: {error[:400]}")
