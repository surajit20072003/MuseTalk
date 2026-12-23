# MuseTalk dashboard

Saved avatar + text (or audio) -> lip-synced video on whichever of the 3 GPUs is free.

- **Generate:** `http://<server>:7895/`  ·  **History:** `http://<server>:7895/history`
- **Login:** `DASHBOARD_USER` / `DASHBOARD_PASSWORD` in `dashboard/.env`. The connection is plain HTTP;
  use an SSH tunnel (`ssh -L 7895:localhost:7895 <server>`) on untrusted networks.

## Start

    cd /nvme0n1-disk/nvme01/MuseTalk
    setsid nohup bash dashboard/start.sh > dashboard/logs/server.log 2>&1 < /dev/null &

To start at boot instead (stop the manual process first):

    sudo cp dashboard/musetalk-dashboard.service /etc/systemd/system/
    sudo systemctl daemon-reload && sudo systemctl enable --now musetalk-dashboard

Worker logs: `dashboard/logs/worker_gpu{0,1,2}.log`.

## Needs
- `voxcpm-api` (port 7861) for VoxCPM voices. It accepts `inference_timesteps`; the dashboard sends 16.
- Sarvam and OpenRouter keys in `dashboard/.env` (OpenRouter only for translation).
- Avatars from `AVATAR_LIBRARY_DIR` (HeyGem's library, read only). HeyGem services are not used.

## Settings (`dashboard/.env`)
| Name | Default | Meaning |
|---|---|---|
| `VOXCPM_STEPS` | 16 | Default VoxCPM voice steps |
| `MUSETALK_LOOP_SECONDS` | 60 | How much of the avatar video is looped (max 60) |
| `MUSETALK_MIN_FREE_MIB` | 9000 | Free GPU memory needed to start a worker |
| `MUSETALK_IDLE_UNLOAD_S` | 300 | Idle time before a worker is unloaded |
| `MUSETALK_GPU_IDS` | 0,1,2 | GPUs to use |

## API (HTTP Basic login)

    curl -u USER:PASS http://localhost:7895/api/avatars
    curl -u USER:PASS -H 'Content-Type: application/json' http://localhost:7895/api/generate \
      -d '{"avatar_id":"avatar_947bb537","engine":"voxcpm","language":"english","text":"Hello"}'
    curl -u USER:PASS http://localhost:7895/api/jobs/<job_id>
    curl -u USER:PASS -O http://localhost:7895/outputs/<job_id>.mp4

`engine`: `voxcpm`, `sarvam` (v3), `sarvam_v4` (set `voice`), or `upload` (set `upload_name` from `POST /api/upload`).
