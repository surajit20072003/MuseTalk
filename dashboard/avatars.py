"""Read-only view of the saved avatar library that HeyGem also uses (meta.json plus one folder per avatar)."""
import json
import re
import subprocess
from typing import List, Optional

import config

_ID_RE = re.compile(r"^avatar_[A-Za-z0-9_-]+$")
_probe_cache = {}


def _probe(path) -> dict:
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _probe_cache:
        info = {"duration": 0.0, "width": 0, "height": 0}
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height:format=duration", "-of", "json", str(path)],
                capture_output=True, text=True, timeout=30, check=True,
            ).stdout
            data = json.loads(out)
            info["duration"] = float(data.get("format", {}).get("duration") or 0)
            stream = (data.get("streams") or [{}])[0]
            info["width"], info["height"] = stream.get("width", 0), stream.get("height", 0)
        except Exception:
            return info
        _probe_cache[key] = info
    return _probe_cache[key]


def get(avatar_id: str) -> Optional[dict]:
    """Return one usable avatar, or None. Paths are built from the ID, never taken from meta.json."""
    if not _ID_RE.match(avatar_id or ""):
        return None
    try:
        entry = json.loads((config.AVATAR_LIBRARY_DIR / "meta.json").read_text(encoding="utf-8")).get(avatar_id)
    except (OSError, ValueError):
        return None
    folder = config.AVATAR_LIBRARY_DIR / avatar_id
    video, audio = folder / "source.mp4", folder / "audio.wav"
    if not entry or not video.is_file() or not audio.is_file():
        return None
    info = _probe(video)
    if info["duration"] < 1.0:  # placeholder or broken clips
        return None
    return {"id": avatar_id, "name": entry.get("name") or avatar_id,
            "created_at": entry.get("created_at", ""), "video": video, "audio": audio, **info}


def list_all() -> List[dict]:
    try:
        meta = json.loads((config.AVATAR_LIBRARY_DIR / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    found = [a for a in (get(avatar_id) for avatar_id in meta) if a]
    return sorted(found, key=lambda a: a["created_at"], reverse=True)


def reference_audio(avatar: dict, language: str):
    """Language-specific recording if the avatar has one, otherwise its default voice."""
    specific = avatar["video"].parent / f"audio_{language}.wav"
    return specific if specific.is_file() else avatar["audio"]
