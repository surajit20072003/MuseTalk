"""Settings and paths for the MuseTalk dashboard. Values come from the environment or dashboard/.env."""
import os
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
MUSETALK_ROOT = DASHBOARD_DIR.parent


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


_load_env_file(DASHBOARD_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name) or default


PORT = int(_env("MUSETALK_DASHBOARD_PORT", "7895"))
USER = _env("DASHBOARD_USER", "admin")
PASSWORD = _env("DASHBOARD_PASSWORD")

# Job data. MUSETALK_DATA_DIR lets a test instance keep its history and files apart.
DATA_DIR = Path(_env("MUSETALK_DATA_DIR", str(DASHBOARD_DIR)))
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
AUDIO_DIR = DATA_DIR / "audio"
WORK_DIR = DATA_DIR / "work"
HISTORY_FILE = OUTPUTS_DIR / "history.json"
CACHE_DIR = DASHBOARD_DIR / "cache"
LOG_DIR = DASHBOARD_DIR / "logs"
STATIC_DIR = Path(_env("MUSETALK_STATIC_DIR", str(DASHBOARD_DIR / "static")))

# Saved avatars, shared with HeyGem (read only).
AVATAR_LIBRARY_DIR = Path(_env("AVATAR_LIBRARY_DIR",
                               "/nvme0n1-disk/nvme01/HeyGem/webapp_chatterbox/library"))

SARVAM_API_KEY = _env("SARVAM_API_KEY")
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY")
OPENROUTER_MODEL = _env("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")
VOXCPM_URL = _env("VOXCPM_URL", "http://127.0.0.1:7861").rstrip("/")
VOXCPM_API_KEY = _env("VOXCPM_API_KEY")
VOXCPM_STEPS = int(_env("VOXCPM_STEPS", "16"))

# GPU scheduling
GPU_IDS = [int(x) for x in _env("MUSETALK_GPU_IDS", "0,1,2").split(",") if x.strip()]
MIN_FREE_MIB = int(_env("MUSETALK_MIN_FREE_MIB", "9000"))        # to start a new worker
WARM_FREE_MIB = int(_env("MUSETALK_WARM_FREE_MIB", "1500"))      # extra headroom for a loaded worker
IDLE_UNLOAD_S = int(_env("MUSETALK_IDLE_UNLOAD_S", "300"))
WORKER_SILENCE_S = int(_env("MUSETALK_WORKER_SILENCE_S", "3600"))
LOOP_SECONDS = int(_env("MUSETALK_LOOP_SECONDS", "60"))
MIN_DISK_GB = int(_env("MUSETALK_MIN_DISK_GB", "5"))

for _d in (UPLOADS_DIR, OUTPUTS_DIR, AUDIO_DIR, WORK_DIR, CACHE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
