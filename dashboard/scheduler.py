"""Job store, voice step and automatic 3-GPU render scheduler.

Job states: queued -> voice -> waiting_gpu -> running -> completed | failed
One MuseTalk worker process per GPU, started on demand and unloaded when idle.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import avatars
import config
import voice

ACTIVE = {"queued", "voice", "waiting_gpu", "running"}


def _now() -> str:
    return datetime.now().isoformat()


def gpu_stats() -> list:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        idx, name, used, free, total, util = [p.strip() for p in line.split(",")]
        rows.append({"id": int(idx), "name": name, "used_mib": int(used), "free_mib": int(free),
                     "total_mib": int(total), "util_pct": int(util)})
    return rows


def audio_seconds(path) -> float:
    try:
        return round(float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()), 2)
    except Exception:
        return 0.0


class WorkerDied(RuntimeError):
    """The worker process is gone (crash, kill or hang); the job can be retried elsewhere."""


class Worker:
    """The MuseTalk process bound to one GPU."""

    def __init__(self, gpu_id: int):
        self.gpu_id = gpu_id
        self.proc = None
        self.job_id = None
        self.last_used = 0.0
        self.log_path = config.LOG_DIR / f"worker_gpu{gpu_id}.log"

    @property
    def warm(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.warm:
            return
        env = os.environ.copy()
        # PCI order makes CUDA numbering match nvidia-smi numbering.
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(self.gpu_id),
                   MPLCONFIGDIR="/tmp/matplotlib", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        for secret in ("DASHBOARD_PASSWORD", "SARVAM_API_KEY", "OPENROUTER_API_KEY", "VOXCPM_API_KEY"):
            env.pop(secret, None)
        venv_python = config.MUSETALK_ROOT / "venv" / "bin" / "python"
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                [str(venv_python if venv_python.exists() else sys.executable),
                 str(config.DASHBOARD_DIR / "worker.py")],
                cwd=str(config.MUSETALK_ROOT), env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
            )
        if self.read_event(600).get("event") != "ready":
            raise WorkerDied("GPU worker did not start")

    def read_event(self, silence_s: float) -> dict:
        """Next JSON event. Kills a worker that stays silent for too long."""
        timer = threading.Timer(silence_s, self.proc.kill)
        timer.start()
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise WorkerDied(f"GPU worker stopped unexpectedly.\n{self.log_tail()}")
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # stray library output
                if isinstance(event, dict) and "event" in event:
                    return event
        finally:
            timer.cancel()

    def send(self, message: dict):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def log_tail(self, lines: int = 15) -> str:
        try:
            with open(self.log_path, "rb") as f:
                f.seek(max(0, os.path.getsize(self.log_path) - 6000))
                return "\n".join(f.read().decode(errors="replace").splitlines()[-lines:])
        except OSError:
            return ""

    def stop(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=10)


class Scheduler:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.jobs = {}
        self.waiting = deque()
        self.workers = {g: Worker(g) for g in config.GPU_IDS}
        self.voice_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="voice")
        self._load()
        self._recover()
        threading.Thread(target=self._dispatch_loop, daemon=True).start()

    # ---- persistence -------------------------------------------------------
    def _load(self):
        if not config.HISTORY_FILE.exists():
            return
        try:
            self.jobs = json.loads(config.HISTORY_FILE.read_text(encoding="utf-8"))
        except ValueError:
            # keep the damaged file instead of overwriting the history
            shutil.copy(config.HISTORY_FILE, config.HISTORY_FILE.with_suffix(f".corrupt-{int(time.time())}"))

    def save(self):
        with self.lock:
            tmp = config.HISTORY_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.jobs, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, config.HISTORY_FILE)

    def _recover(self):
        """Queue unfinished jobs again after a restart."""
        for job in sorted(self.jobs.values(), key=lambda j: j.get("created_at") or ""):
            if job.get("status") not in ACTIVE:
                continue
            audio = job.get("audio_path")
            if job.get("avatar_id") and audio and os.path.isfile(audio):
                self._enqueue(job["job_id"])
            elif job.get("avatar_id") and job.get("engine") != "upload":
                self._update(job["job_id"], status="queued", detail="Restarted, generating voice again")
                self.voice_pool.submit(self._voice_step, job["job_id"])
            else:
                self._fail(job["job_id"], "Server restarted before job completed")
        self.save()

    # ---- job state ---------------------------------------------------------
    def _update(self, job_id, persist=False, **fields):
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(fields)
                if persist:
                    self.save()

    def _fail(self, job_id, error):
        self._update(job_id, True, status="failed", stage="failed", error=str(error)[:2000], completed_at=_now())

    def submit(self, job: dict):
        with self.lock:
            self.jobs[job["job_id"]] = job
            self.save()
        if job["engine"] == "upload":
            self._enqueue(job["job_id"])
        else:
            self.voice_pool.submit(self._voice_step, job["job_id"])

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def list(self):
        with self.lock:
            return [dict(j) for j in self.jobs.values()]

    def active_count(self) -> int:
        with self.lock:
            return sum(j.get("status") in ACTIVE for j in self.jobs.values())

    def delete(self, job_id) -> bool:
        """Delete a finished job, or cancel one that is still waiting for a GPU."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return False
            if job.get("status") in {"queued", "voice", "running"}:
                raise ValueError("This job is being processed and cannot be deleted yet")
            if job_id in self.waiting:
                self.waiting.remove(job_id)
            for path in (config.OUTPUTS_DIR / f"{job_id}.mp4", config.AUDIO_DIR / f"{job_id}.wav"):
                path.unlink(missing_ok=True)
            del self.jobs[job_id]
            self.save()
            return True

    # ---- voice step --------------------------------------------------------
    def _voice_step(self, job_id):
        try:
            job = self.get(job_id)
            if not job:
                return
            started = time.time()
            self._update(job_id, True, status="voice", stage="voice", progress=2, started_at=_now(),
                         detail="Preparing text...")
            avatar = avatars.get(job["avatar_id"])
            if not avatar:
                raise RuntimeError("The saved avatar no longer exists")
            text = voice.prepare_text(job["text"], job["language"], job["translate"])
            if text != job["text"]:
                self._update(job_id, spoken_text=text)
            path = voice.synthesize(
                job_id, job["engine"], text, job["language"], job["voice"], job["emotion"], job["steps"],
                avatars.reference_audio(avatar, job["language"]),
                lambda detail: self._update(job_id, detail=detail),
            )
            self._update(job_id, audio_path=str(path), audio_seconds=audio_seconds(path),
                         voice_s=round(time.time() - started, 1))
            self._enqueue(job_id)
        except Exception as exc:
            self._fail(job_id, exc)

    def _enqueue(self, job_id, front=False):
        self._update(job_id, True, status="waiting_gpu", stage="waiting_gpu", progress=5, gpu_id=None,
                     detail="Waiting for a free GPU")
        with self.lock:
            if front:
                self.waiting.appendleft(job_id)
            else:
                self.waiting.append(job_id)
        self.wake.set()

    # ---- GPU scheduling ----------------------------------------------------
    def _dispatch_loop(self):
        while True:
            self.wake.wait(timeout=3)
            self.wake.clear()
            try:
                self._unload_idle()
                while self._dispatch_one():
                    pass
            except Exception as exc:  # the dispatcher must never die
                print(f"[scheduler] {exc}", flush=True)

    def _dispatch_one(self) -> bool:
        with self.lock:
            if not self.waiting:
                return False
        free = {g["id"]: g["free_mib"] for g in gpu_stats()}
        with self.lock:
            if not self.waiting:
                return False
            job_id = self.waiting[0]
            excluded = self.jobs[job_id].get("excluded_gpus", [])
            eligible = [
                w for g, w in self.workers.items()
                if w.job_id is None and g not in excluded
                and free.get(g, 0) >= (config.WARM_FREE_MIB if w.warm else config.MIN_FREE_MIB)
            ]
            if not eligible:
                self.jobs[job_id]["detail"] = (
                    f"Waiting for a free GPU (a new worker needs {config.MIN_FREE_MIB / 1024:.0f} GB free)")
                return False
            worker = max(eligible, key=lambda w: (w.warm, free.get(w.gpu_id, 0)))
            self.waiting.popleft()
            worker.job_id = job_id
        self._update(job_id, True, status="running", stage="initializing_worker", gpu_id=worker.gpu_id,
                     detail=f"Starting on GPU {worker.gpu_id}...",
                     started_at=self.jobs[job_id].get("started_at") or _now())
        threading.Thread(target=self._render, args=(job_id, worker), daemon=True).start()
        return True

    def _render(self, job_id, worker: Worker):
        work_dir = config.WORK_DIR / job_id
        retry = False
        try:
            job = self.get(job_id)
            avatar = avatars.get(job["avatar_id"])
            if not avatar:
                raise RuntimeError("The saved avatar no longer exists")
            worker.start()
            params = job["params"]
            worker.send({
                "cmd": "run", "source_path": str(avatar["video"]), "audio_path": job["audio_path"],
                "output_path": str(config.OUTPUTS_DIR / f"{job_id}.mp4"), "work_dir": str(work_dir),
                "cache_root": str(config.CACHE_DIR), "mode": "cached", **params,
            })
            while True:
                event = worker.read_event(config.WORKER_SILENCE_S)
                if event["event"] == "progress":
                    self._update(job_id, stage=event.get("stage"), progress=event.get("percent", 0),
                                 detail=event.get("detail", ""))
                elif event["event"] == "done":
                    self._update(job_id, True, status="completed", stage="completed", progress=100,
                                 detail="Render complete", output_url=f"/outputs/{job_id}.mp4",
                                 metrics=event.get("metrics", {}), error=None, completed_at=_now())
                    return
                elif event["event"] == "error":
                    raise RuntimeError(event.get("error", "Unknown worker error"))
        except Exception as exc:
            message = str(exc)
            # poll() can still say "running" just after a crash, so go by the exception type
            broken = (isinstance(exc, (WorkerDied, BrokenPipeError)) or not worker.warm
                      or "out of memory" in message.lower())
            if broken:
                worker.stop()
            attempts = (self.get(job_id) or {}).get("attempts", 0) + 1
            if broken and attempts < 2:
                retry = True
                excluded = [worker.gpu_id] if len(self.workers) > 1 else []
                self._update(job_id, attempts=attempts, excluded_gpus=excluded)
            else:
                (config.OUTPUTS_DIR / f"{job_id}.mp4").unlink(missing_ok=True)
                self._fail(job_id, message)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            with self.lock:
                worker.job_id = None
                worker.last_used = time.time()
            if retry:
                self._enqueue(job_id, front=True)
            self.wake.set()

    def _unload_idle(self):
        self._unload(lambda w: time.time() - w.last_used > config.IDLE_UNLOAD_S)

    def _unload(self, condition) -> list:
        """Stop idle workers that match; they are marked busy while stopping."""
        with self.lock:
            chosen = [w for w in self.workers.values() if w.warm and w.job_id is None and condition(w)]
            for w in chosen:
                w.job_id = "unloading"
        for w in chosen:
            try:
                w.stop()
            finally:
                w.job_id = None
        return [w.gpu_id for w in chosen]

    def unload_all(self) -> list:
        return self._unload(lambda w: True)

    def gpus(self) -> list:
        rows = gpu_stats()
        for row in rows:
            worker = self.workers.get(row["id"])
            busy = worker.job_id if worker else None
            row.update(enabled=worker is not None, warm_worker=bool(worker and worker.warm), job_id=busy)
        return rows

    def shutdown(self):
        for w in self.workers.values():
            if w.warm:
                w.proc.kill()
