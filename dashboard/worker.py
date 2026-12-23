#!/usr/bin/env python3
"""Persistent GPU worker for MuseTalk v1.5 inference.

Reads newline-delimited JSON commands from stdin and writes JSON status/result
events to stdout. Model output and progress bars go to stderr so stdout stays
strictly machine-readable.
"""
import fcntl
import gc
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
import traceback

MUSETALK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(MUSETALK_ROOT)
if MUSETALK_ROOT not in sys.path:
    sys.path.insert(0, MUSETALK_ROOT)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# Redirect MuseTalk/tqdm console chatter to stderr; keep stdout for IPC JSON.
_IPC_OUT = sys.stdout
sys.stdout = sys.stderr

import cv2
import numpy as np
import torch
from transformers import WhisperModel

from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.blending import get_image, get_image_blending, get_image_prepare_material
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.preprocessing import coord_placeholder, get_landmark_and_bbox
from musetalk.utils.utils import load_all_model

CACHE_VERSION = 1
# how many source frames may be held in memory at once (a 720p frame is 2.8 MB, a 1080p frame 6.2 MB)
MAX_SOURCE_BYTES = float(os.environ.get("MUSETALK_MAX_SOURCE_GB", "14")) * 1e9


def emit(event: str, **payload):
    """Write a single JSON event line to the IPC pipe."""
    msg = {"event": event, **payload}
    _IPC_OUT.write(json.dumps(msg) + "\n")
    _IPC_OUT.flush()


class MuseTalkEngine:
    """Holds warm MuseTalk v1.5 models and runs cached or one-shot renders."""

    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.models_loaded = False
        self.loaded_fp16 = None
        self.vae = None
        self.unet = None
        self.pe = None
        self.whisper = None
        self.audio_processor = None
        self.timesteps = None
        self.face_parsers = {}

    def ensure_models(self, use_float16: bool):
        """Load models lazily and reload only if precision changes."""
        if self.models_loaded and self.loaded_fp16 == use_float16:
            return
        if self.models_loaded:
            self._unload_core()

        emit("progress", stage="loading_models", percent=5, detail="Loading MuseTalk v1.5 weights onto GPU...")
        vae, unet, pe = load_all_model(
            unet_model_path="./models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="./models/musetalkV15/musetalk.json",
            device=self.device,
        )
        if use_float16:
            pe = pe.half()
            vae.vae = vae.vae.half()
            unet.model = unet.model.half()

        pe = pe.to(self.device)
        vae.vae = vae.vae.to(self.device)
        unet.model = unet.model.to(self.device)

        weight_dtype = unet.model.dtype
        audio_processor = AudioProcessor(feature_extractor_path="./models/whisper")
        whisper = WhisperModel.from_pretrained("./models/whisper")
        whisper = whisper.to(device=self.device, dtype=weight_dtype).eval()
        whisper.requires_grad_(False)

        self.vae = vae
        self.unet = unet
        self.pe = pe
        self.audio_processor = audio_processor
        self.whisper = whisper
        self.timesteps = torch.tensor([0], device=self.device)
        self.loaded_fp16 = use_float16
        self.models_loaded = True

    def _unload_core(self):
        self.vae = None
        self.unet = None
        self.pe = None
        self.whisper = None
        self.audio_processor = None
        self.timesteps = None
        self.models_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_face_parser(self, left_cheek_width: int, right_cheek_width: int) -> FaceParsing:
        key = (int(left_cheek_width), int(right_cheek_width))
        if key not in self.face_parsers:
            self.face_parsers[key] = FaceParsing(
                left_cheek_width=key[0],
                right_cheek_width=key[1],
            )
        return self.face_parsers[key]

    @staticmethod
    def _file_sha256(file_path: str) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _is_image(file_path: str) -> bool:
        ext = os.path.splitext(file_path)[1].lower()
        return ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    @staticmethod
    def _read_source_frames(source_path: str, max_frames: int, target_fps: int):
        """Read image or up to max_frames from a video without dumping PNGs."""
        if MuseTalkEngine._is_image(source_path):
            img = cv2.imread(source_path)
            if img is None:
                raise ValueError(f"Unable to read image: {source_path}")
            return [img], float(target_fps or 25), True

        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {source_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not math.isfinite(src_fps) or src_fps <= 1:
            src_fps = 25.0
        size = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * 3
        fits = max(250, int(MAX_SOURCE_BYTES // size)) if size > 0 else 1500
        limit = fits if max_frames <= 0 else min(max_frames, fits)     # max_frames 0: the whole video, as far as it fits

        frames = []
        while len(frames) < limit:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if not frames:
            raise ValueError(f"No readable frames found in video: {source_path}")
        return frames, float(src_fps), False

    @staticmethod
    def _normalize_audio(audio_path: str, work_dir: str) -> str:
        """Convert any audio input to 16 kHz mono PCM WAV for Whisper + muxing."""
        norm_wav = os.path.join(work_dir, "normalized_16k.wav")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", audio_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            norm_wav,
        ]
        subprocess.run(cmd, check=True)
        return norm_wav

    def _detect_and_prepare_frames(
        self,
        source_frames: list,
        work_dir: str,
        extra_margin: int,
        parsing_mode: str,
        fp: FaceParsing,
        compute_masks: bool,
    ):
        """Run DWPose + SFD landmark detection, VAE encoding, and optional masks."""
        tmp_png_dir = os.path.join(work_dir, "prep_png")
        os.makedirs(tmp_png_dir, exist_ok=True)
        img_paths = []
        for idx, frame in enumerate(source_frames):
            p = os.path.join(tmp_png_dir, f"{idx:06d}.png")
            cv2.imwrite(p, frame)
            img_paths.append(p)

        coord_list, frame_list = get_landmark_and_bbox(img_paths, 0)
        shutil.rmtree(tmp_png_dir, ignore_errors=True)

        # Fill missing face bboxes with nearest valid bbox if possible, else placeholder.
        valid_indices = [i for i, b in enumerate(coord_list) if b != coord_placeholder]
        if not valid_indices:
            raise RuntimeError("No face detected in source video/image.")

        latents_list = []
        adjusted_coords = []
        for idx, (bbox, frame) in enumerate(zip(coord_list, frame_list)):
            if bbox == coord_placeholder:
                adjusted_coords.append(coord_placeholder)
                latents_list.append(None)
                continue
            x1, y1, x2, y2 = bbox
            y2 = min(int(y2) + extra_margin, frame.shape[0])
            x1, y1, x2 = max(0, int(x1)), max(0, int(y1)), min(frame.shape[1], int(x2))
            if x2 <= x1 or y2 <= y1:
                adjusted_coords.append(coord_placeholder)
                latents_list.append(None)
                continue
            adjusted_coords.append([x1, y1, x2, y2])
            crop_frame = frame[y1:y2, x1:x2]
            resized = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents = self.vae.get_latents_for_unet(resized).cpu()
            latents_list.append(latents)

        masks = None
        mask_coords = None
        if compute_masks:
            masks = []
            mask_coords = []
            for frame, bbox in zip(frame_list, adjusted_coords):
                if bbox == coord_placeholder:
                    masks.append(None)
                    mask_coords.append(None)
                else:
                    mask, crop_box = get_image_prepare_material(
                        frame, bbox, fp=fp, mode=parsing_mode
                    )
                    masks.append(mask)
                    mask_coords.append(crop_box)

        return adjusted_coords, latents_list, masks, mask_coords

    def _get_or_build_avatar_cache(self, req: dict, work_dir: str, fp: FaceParsing):
        """Build or load the cache while holding a per-entry file lock shared by all GPU workers."""
        source_hash = self._file_sha256(req["source_path"])[:16]
        key = (f"v{CACHE_VERSION}_{source_hash}_m{int(req.get('extra_margin', 10))}_{req.get('parsing_mode', 'jaw')}"
               f"_l{int(req.get('left_cheek_width', 90))}_r{int(req.get('right_cheek_width', 90))}"
               f"_n{int(req.get('max_frames', 250))}")
        os.makedirs(req["cache_root"], exist_ok=True)
        with open(os.path.join(req["cache_root"], key + ".lock"), "w") as lock:
            emit("progress", stage="preparing_avatar", percent=10, detail="Opening avatar cache...")
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._load_or_build_cache(req, work_dir, fp, source_hash, key)

    def _load_or_build_cache(self, req: dict, work_dir: str, fp: FaceParsing, source_hash: str, key_raw: str):
        """Return (frames, coords, latents, masks, mask_coords, fps, cache_hit)."""
        source_path = req["source_path"]
        extra_margin = int(req.get("extra_margin", 10))
        parsing_mode = req.get("parsing_mode", "jaw")
        left_cheek = int(req.get("left_cheek_width", 90))
        right_cheek = int(req.get("right_cheek_width", 90))
        max_frames = int(req.get("max_frames", 250))
        target_fps = int(req.get("fps", 25))

        cache_dir = os.path.join(req["cache_root"], key_raw)
        meta_path = os.path.join(cache_dir, "avatar_cache.pkl")
        latents_path = os.path.join(cache_dir, "latents.pt")

        source_frames, fps, is_image = self._read_source_frames(source_path, max_frames, target_fps)
        if not is_image and req.get("fps_override"):
            fps = float(req["fps_override"])

        if os.path.exists(meta_path) and os.path.exists(latents_path):
            emit("progress", stage="preparing_avatar", percent=20, detail="Loaded cached avatar landmarks & masks")
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            latents_list = torch.load(latents_path, map_location="cpu")
            # Decode PNG-compressed masks back to uint8 arrays.
            masks = []
            for m_bytes in meta["masks_png"]:
                if m_bytes is None:
                    masks.append(None)
                else:
                    arr = cv2.imdecode(np.frombuffer(m_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    masks.append(arr)
            return source_frames, meta["coords"], latents_list, masks, meta["mask_coords"], fps, True

        emit(
            "progress",
            stage="preparing_avatar",
            percent=15,
            detail=f"Extracting landmarks & masks for {len(source_frames)} source frame(s)...",
        )
        coords, latents_list, masks, mask_coords = self._detect_and_prepare_frames(
            source_frames, work_dir, extra_margin, parsing_mode, fp, compute_masks=True
        )

        os.makedirs(cache_dir, exist_ok=True)
        masks_png = []
        for m in masks:
            if m is None:
                masks_png.append(None)
            else:
                ok, buf = cv2.imencode(".png", m)
                masks_png.append(buf.tobytes() if ok else None)

        with open(meta_path + ".tmp", "wb") as f:
            pickle.dump(
                {
                    "version": CACHE_VERSION,
                    "source_hash": source_hash,
                    "coords": coords,
                    "mask_coords": mask_coords,
                    "masks_png": masks_png,
                    "fps": fps,
                },
                f,
            )
        torch.save(latents_list, latents_path + ".tmp")
        os.replace(latents_path + ".tmp", latents_path)
        os.replace(meta_path + ".tmp", meta_path)
        return source_frames, coords, latents_list, masks, mask_coords, fps, False

    @staticmethod
    def _ping_pong_index(frame_idx: int, num_source_frames: int) -> int:
        if num_source_frames <= 1:
            return 0
        cycle = 2 * num_source_frames
        pos = frame_idx % cycle
        return pos if pos < num_source_frames else (cycle - 1 - pos)

    @torch.no_grad()
    def run_job(self, req: dict) -> dict:
        t0 = time.time()
        use_fp16 = bool(req.get("use_float16", True))
        batch_size = max(1, int(req.get("batch_size", 8)))
        extra_margin = int(req.get("extra_margin", 10))
        parsing_mode = req.get("parsing_mode", "jaw")
        left_cheek = int(req.get("left_cheek_width", 90))
        right_cheek = int(req.get("right_cheek_width", 90))
        mode = req.get("mode", "cached")
        max_frames = int(req.get("max_frames", 250))
        target_fps = int(req.get("fps", 25))

        work_dir = req["work_dir"]
        os.makedirs(work_dir, exist_ok=True)

        self.ensure_models(use_fp16)
        fp = self.get_face_parser(left_cheek, right_cheek)

        t_prep0 = time.time()
        if mode == "cached":
            frames, coords, latents_list, masks, mask_coords, fps, cache_hit = self._get_or_build_avatar_cache(
                req, work_dir, fp
            )
        else:
            cache_hit = False
            frames, fps, is_image = self._read_source_frames(req["source_path"], max_frames, target_fps)
            if not is_image and req.get("fps_override"):
                fps = float(req["fps_override"])
            emit(
                "progress",
                stage="preparing_avatar",
                percent=15,
                detail=f"Extracting landmarks for {len(frames)} frame(s) (one-shot)...",
            )
            coords, latents_list, masks, mask_coords = self._detect_and_prepare_frames(
                frames, work_dir, extra_margin, parsing_mode, fp, compute_masks=False
            )
        prep_s = time.time() - t_prep0

        # Audio feature extraction
        t_aud0 = time.time()
        emit("progress", stage="extracting_audio", percent=35, detail="Extracting Whisper audio features...")
        norm_wav = self._normalize_audio(req["audio_path"], work_dir)
        whisper_feats, librosa_len = self.audio_processor.get_audio_feature(
            norm_wav, weight_dtype=self.unet.model.dtype
        )
        fps_int = max(1, int(round(fps)))
        whisper_chunks = self.audio_processor.get_whisper_chunk(
            whisper_feats,
            self.device,
            self.unet.model.dtype,
            self.whisper,
            librosa_len,
            fps=fps_int,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        audio_s = time.time() - t_aud0

        video_num = len(whisper_chunks)
        if video_num == 0:
            raise RuntimeError("Audio is too short to produce video frames.")

        # Ensure output dims are even for libx264 yuv420p
        h_src, w_src = frames[0].shape[:2]
        out_w = w_src if w_src % 2 == 0 else w_src - 1
        out_h = h_src if h_src % 2 == 0 else h_src - 1

        output_path = req["output_path"]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", str(fps_int),
            "-i", "-",
            "-i", req["audio_path"],  # original quality; norm_wav is only for analysis
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_path,
        ]

        t_inf0 = time.time()
        emit("progress", stage="inferring", percent=45, detail=f"Synthesizing {video_num} frames on GPU...")
        ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        try:
            num_src = len(frames)
            valid_queue_indices = []
            whisper_batch = []
            latent_batch = []

            def flush_batch(batch_indices, w_batch, l_batch):
                preds = {}
                if w_batch:
                    w_tensor = torch.stack(w_batch).to(self.device)
                    l_tensor = torch.cat(l_batch, dim=0).to(device=self.device, dtype=self.unet.model.dtype)
                    audio_feat = self.pe(w_tensor)
                    pred_latents = self.unet.model(
                        l_tensor, self.timesteps, encoder_hidden_states=audio_feat
                    ).sample
                    recon = self.vae.decode_latents(pred_latents.to(dtype=self.vae.vae.dtype))
                    for k, frame_i in enumerate(batch_indices):
                        preds[frame_i] = recon[k]
                return preds

            processed = 0
            pending_indices = []
            for frame_i in range(video_num):
                src_i = self._ping_pong_index(frame_i + int(req.get("start_frame", 0)), num_src)
                pending_indices.append((frame_i, src_i))
                if latents_list[src_i] is not None:
                    valid_queue_indices.append(frame_i)
                    whisper_batch.append(whisper_chunks[frame_i])
                    latent_batch.append(latents_list[src_i])

                is_last = frame_i == video_num - 1
                if len(latent_batch) >= batch_size or (is_last and pending_indices):
                    preds = flush_batch(valid_queue_indices, whisper_batch, latent_batch)
                    for f_idx, s_idx in pending_indices:
                        ori = frames[s_idx]
                        bbox = coords[s_idx]
                        if f_idx in preds and bbox != coord_placeholder:
                            x1, y1, x2, y2 = bbox
                            res_face = cv2.resize(preds[f_idx].astype(np.uint8), (x2 - x1, y2 - y1))
                            if mode == "cached" and masks is not None and masks[s_idx] is not None:
                                out_frame = get_image_blending(
                                    ori.copy(), res_face, bbox, masks[s_idx], mask_coords[s_idx]
                                )
                            else:
                                out_frame = get_image(
                                    ori.copy(), res_face, bbox, mode=parsing_mode, fp=fp
                                )
                        else:
                            out_frame = ori
                        if out_frame.shape[0] != out_h or out_frame.shape[1] != out_w:
                            out_frame = out_frame[:out_h, :out_w]
                        ff_proc.stdin.write(np.ascontiguousarray(out_frame).tobytes())
                        processed += 1

                    pct = 45 + int(50 * processed / video_num)
                    emit(
                        "progress",
                        stage="inferring",
                        percent=min(95, pct),
                        detail=f"Rendered {processed}/{video_num} frames",
                    )
                    valid_queue_indices = []
                    whisper_batch = []
                    latent_batch = []
                    pending_indices = []

            ff_proc.stdin.close()
            stderr_bytes = ff_proc.stderr.read()
            retcode = ff_proc.wait()
            if retcode != 0:
                raise RuntimeError(f"ffmpeg failed ({retcode}): {stderr_bytes.decode(errors='replace')}")
        except Exception:
            try:
                ff_proc.kill()
                ff_proc.wait()
            except Exception:
                pass
            raise

        infer_encode_s = time.time() - t_inf0
        total_s = time.time() - t0
        shutil.rmtree(work_dir, ignore_errors=True)

        return {
            "output_path": output_path,
            "metrics": {
                "frames": video_num,
                "source_frames": len(frames),
                "fps": fps_int,
                "width": out_w,
                "height": out_h,
                "duration_s": round(video_num / fps_int, 2),
                "prep_s": round(prep_s, 2),
                "audio_s": round(audio_s, 2),
                "infer_encode_s": round(infer_encode_s, 2),
                "total_s": round(total_s, 2),
                "effective_fps": round(video_num / max(0.01, infer_encode_s), 2),
                "cache_hit": cache_hit,
                "mode": mode,
                "fp16": use_fp16,
            },
        }


def main():
    engine = MuseTalkEngine()
    emit("ready", pid=os.getpid(), cuda_available=torch.cuda.is_available())
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                emit("pong", models_loaded=engine.models_loaded, fp16=engine.loaded_fp16)
            elif cmd == "run":
                result = engine.run_job(req)
                emit("done", **result)
            elif cmd == "quit":
                emit("bye")
                break
            else:
                emit("error", error=f"Unknown command: {cmd}")
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit("error", error=str(exc))


if __name__ == "__main__":
    main()
