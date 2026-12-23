# MuseTalk: automatic 3-GPU service with Sarvam / VoxCPM and shared avatars

Plan only, written 2026-12-03. No code in this plan has been built yet.

## 1. Goal

One request (saved avatar + text + voice engine) produces a lip-synced video:

- Voice comes from **Sarvam** (cloud) or **VoxCPM** (`voxcpm-api`, port 7861).
- The service picks a GPU by itself and queues when none is free.
- **No HeyGem service is needed.** MuseTalk and HeyGem only share the saved avatar folder.

## 2. How the two existing 3-GPU systems work

| | VoxCPM (`voxcpm-api`) | HeyGem (`webapp_chatterbox`) |
|---|---|---|
| Front | FastAPI on 7861, `X-API-Key` | Flask on 5004 |
| GPU workers | One process per GPU (7862-7864, local only) | One Docker container per GPU (8390-8392) plus Chatterbox workers |
| Choosing a GPU | First one its own scheduler marks free, under a lock | Same idea (`reserve_gpu_for_task`) |
| Queue | In memory, job records in Redis | In memory, history file |
| GPU memory | Model loads per request and unloads after it | Managed by workers |
| Restart | systemd plus a watchdog loop | systemd |

Copy from VoxCPM: one worker per GPU, locked reservation, FIFO queue, watchdog, systemd, jobs that survive a restart.

Do not copy: neither scheduler checks real free GPU memory, and neither knows about the other services on these GPUs.

## 3. Facts that shape the design

| Fact | Consequence |
|---|---|
| All 3 GPUs (about 23.4 GB usable each) also run HeyGem, VoxCPM, studio and other services | Check real free memory before starting a job |
| A MuseTalk worker used about 7.4 GB in testing | Require about 9 GB free; unload idle workers |
| VoxCPM needs about 5.4 GB; load 19-24 s, generation 6-40 s in recent logs | Finish the voice step before reserving a MuseTalk GPU |
| VoxCPM logs show past out-of-memory failures (Aug-Oct 2026) | Retry failed voice and render steps |
| MuseTalk rendered 13-17 frames per second here | A 10-minute video would take roughly 17 minutes on one GPU (estimate) |
| The worker puts the 16 kHz analysis audio into the final video | Fix: use the original voice file (Sarvam 24 kHz, VoxCPM 48 kHz) |
| VoxCPM2 lists Hindi and English, but no other Indian language | Use Sarvam for other Indian languages |
| HeyGem currently translates English into Indian languages | Without HeyGem, MuseTalk needs its own translation (see decision 1) |

## 4. Architecture

```
Browser or API client
        |
        v
MuseTalk API :7895   (login or API key)
        |
        |-- 1. Voice step (uses no MuseTalk GPU)
        |       text clean-up -> optional translation
        |       -> Sarvam API            (sarvam, sarvam_v4)
        |       -> voxcpm-api :7861      (reference voice = avatar's audio.wav)
        |
        |-- 2. Render queue (FIFO) -> GPU scheduler
        |            |            |            |
        |         worker GPU0  worker GPU1  worker GPU2
        |
        `-- 3. Finished MP4

On disk, shared:  avatar library (MuseTalk + HeyGem), MuseTalk avatar cache
```

Job states: `queued -> voice -> waiting_gpu -> rendering -> completed | failed`.

### GPU scheduler rules
1. A GPU is eligible when it has no MuseTalk job and at least 9 GB free (an idle warm worker counts as available).
2. Prefer a GPU whose worker already has the model loaded, then the one with most free memory.
3. Reserve under a lock. If none is eligible, the job waits and is rechecked every few seconds.
4. On out-of-memory or worker crash: free the worker, retry once on another GPU, then fail with the reason.
5. A worker unloads after 5 idle minutes (setting).
6. After a restart, unfinished jobs are queued again.

The free-memory check is not a reservation: another service can take the memory right after it. Rule 4 covers that.

No Redis: the existing job file with atomic writes, or SQLite, is enough for one API process.

### Voice step
- **Sarvam:** MuseTalk gets its own copy of `sarvam_tts.py` and `sarvam_voices_v4.json`, and its own `SARVAM_API_KEY`. Fix in the copy: a failed chunk fails the job (today it is silently skipped); retry on HTTP 429.
- **VoxCPM:** `POST /generate`, poll `/status/{id}`, then `/download/{id}`. Send the avatar's `audio.wav` as `reference_audio`, after checking the file exists (VoxCPM silently uses its default voice otherwise).
- **Long scripts:** VoxCPM takes the whole text in one call. Test long scripts; split by sentence and join if quality drops. Each extra call reloads the model.
- **Math text:** copy HeyGem's `text_normalization.py` so formulas are read aloud correctly.

### Shared avatars
- Read `HeyGem/webapp_chatterbox/library/meta.json` and its files directly from disk. Path is a setting (`AVATAR_LIBRARY_DIR`). Nothing is copied or moved.
- An avatar added in HeyGem appears in MuseTalk without a restart.
- Face source becomes saved avatars only (sample and upload video tabs removed).
- 12 entries exist; hide `i12660canary2` (64x64, 0.4 s test file).
- Source videos run 1.6 to 25 minutes. MuseTalk loops the first part (decision 3). Frames are held in RAM: about 6 MB per 1080p frame, about 1.5 GB for 10 s and 9 GB for 60 s, per worker.
- Face detection is cached per avatar and used by all 3 GPUs. Add a lock and write-then-rename so two workers cannot corrupt one cache.

### API
| Call | Purpose |
|---|---|
| `GET /api/avatars` | Saved avatars |
| `GET /api/voices` | Engines, voices, languages |
| `POST /api/generate` | `avatar_id`, `text`, `engine`, `voice`, `language`, `emotion`, `translate` -> `job_id` |
| `GET /api/jobs/{id}` | State, progress, GPU, video link, error |
| `GET /api/gpus` | Free memory, worker and queue per GPU |

The GPU choice disappears from the page (kept as an optional override in the API).

## 5. Files (`MuseTalk/dashboard/`)

| File | Change |
|---|---|
| `server.py` | New API; remove all HeyGem URLs |
| `scheduler.py` | New: queue, 3 workers, memory check, retry, idle unload |
| `tts/sarvam.py`, `tts/voxcpm.py`, `tts/text.py` | New |
| `avatars.py` | New: read the shared library |
| `worker.py` | Keep original audio; cache lock; report out-of-memory clearly |
| `static/index.html` | Avatar, engine, voice, language, text, one Generate button |
| `.env` | `SARVAM_API_KEY`, `VOXCPM_API_KEY`, login secret, paths. Git-ignored and never served |
| `musetalk-dashboard.service` | New systemd unit |

## 6. Build order

Each phase ends with a check before the next starts.

| Phase | Work | Done when |
|---|---|---|
| 0. Safety | Commit `dashboard/` to git (it is untracked). Add login. Limit file preview to media in the avatar, upload and output folders | Requests without a login are refused; `.env` cannot be downloaded. **Must happen before any key is added** |
| 1. Avatars | `avatars.py`, avatar-only face source | The list matches HeyGem's library |
| 2. Voice | Sarvam and VoxCPM clients, text clean-up | One clip each from Sarvam v3, v4 Flash and VoxCPM with HeyGem stopped or unused |
| 3. Scheduler | 3 workers, queue, memory check, retry, idle unload | 5 jobs at once: 3 run, 2 wait, all finish; killing a worker recovers |
| 4. Page and API | One-step generate | Text to video from one button |
| 5. Service | systemd, logs, output cleanup, pre-built avatar caches | Survives a reboot |
| 6. Optional | Split one long video across 3 GPUs | Faster, with no visible joins |

Phase 3 testing loads all 3 GPUs and can disturb other services, so run it at a quiet time. Phase 2 spends Sarvam credits.

## 7. Risks

- **Shared GPUs:** VoxCPM chooses its GPU without knowing about MuseTalk. Out-of-memory is still possible; retries reduce it but cannot remove it.
- **Disk:** 35 GB free (99% used). `voxcpm-api/outputs` alone is 33 GB. Review and clean it before heavy use.
- **Library writes:** HeyGem writes `meta.json` without a lock. MuseTalk reads only, unless decision 4 says otherwise.
- **Library location:** the files stay inside the HeyGem folder, so deleting that folder removes MuseTalk's avatars too.
- **Quality:** long-video looping and VoxCPM with avatar voices have not been judged by a person yet.

## 8. Decisions needed

| # | Question | Recommendation |
|---|---|---|
| 1 | Translate English text for Indian languages inside MuseTalk? | Yes: copy HeyGem's OpenRouter translator and prompt (needs `OPENROUTER_API_KEY`), with an on/off switch |
| 2 | Keep "upload audio" besides text? | Yes, useful for testing |
| 3 | How much of each avatar video to loop? | 60 s; measure the first-time preparation cost |
| 4 | Add and delete avatars from MuseTalk? | Not in the first version; keep adding them in HeyGem |
