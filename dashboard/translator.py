"""English to Indian language translation via OpenRouter (from HeyGem llm_translator.py, without its local fallback model)."""
import time

import requests

import config

LANGUAGE_NAMES = {
    "kannada": "Kannada", "hindi": "Hindi", "bengali": "Bengali", "tamil": "Tamil", "telugu": "Telugu",
    "malayalam": "Malayalam", "marathi": "Marathi", "gujarati": "Gujarati", "punjabi": "Punjabi", "odia": "Odia",
}


def translate(text: str, language: str) -> str:
    if not config.OPENROUTER_API_KEY:
        raise RuntimeError("Translation needs OPENROUTER_API_KEY in dashboard/.env")
    prompt = (config.DASHBOARD_DIR / "prompts" / "indic_translation_system.md").read_text(encoding="utf-8")
    payload = {
        "model": config.OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": prompt.replace("{TARGET_LANGUAGE}", LANGUAGE_NAMES[language])},
            {"role": "user", "content": text},
        ],
        "max_tokens": 8000,
        "temperature": 0.1,
    }
    error = None
    for attempt in range(3):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
                json=payload, timeout=120,
            )
            if resp.status_code in (401, 402, 403):  # a bad key or no credit will not fix itself
                raise PermissionError(
                    f"OpenRouter refused the request ({resp.status_code}). Put a valid OPENROUTER_API_KEY in "
                    "dashboard/.env and restart, or untick Translate and type the script in the target language.")
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            result = (choice["message"]["content"] or "").strip()
            if choice.get("finish_reason") == "length":
                raise ValueError("translation was cut off; use a shorter script")
            if not result:
                raise ValueError("empty translation")
            return result
        except PermissionError as exc:
            raise RuntimeError(str(exc)) from exc
        except Exception as exc:
            error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Translation to {language} failed: {error}")
