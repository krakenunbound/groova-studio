"""Groova Studio — Local FastAPI server for GroovaMusic Producer (127.0.0.1 only)."""

from __future__ import annotations

import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = Path(os.environ.get("GROOVA_REPO_DIR", str(ROOT_DIR / "repo"))).resolve()
MODEL_DIR = Path(os.environ.get("GROOVA_MODEL_DIR", str(ROOT_DIR / "models"))).resolve()
OUTPUTS_DIR = Path(os.environ.get("GROOVA_OUTPUTS_DIR", str(ROOT_DIR / "outputs"))).resolve()
STUDIO_DIR = Path(__file__).resolve().parent
STATIC_DIR = STUDIO_DIR / "static"
HISTORY_FILE = OUTPUTS_DIR / "history.json"

os.environ.setdefault("HF_HOME", str(ROOT_DIR / ".hf-cache"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT_DIR / ".hf-cache" / "hub"))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PATCH_SECONDS = 0.16  # 4 frames at 25 Hz = 160 ms per acoustic patch
MAX_COMBINED_LENGTH = 9000

shutdown_event = threading.Event()
_watchdog_started = False


def _request_shutdown(force_after: float = 2.0) -> None:
    global _watchdog_started
    shutdown_event.set()
    with state_lock:
        if current_job is not None:
            current_job["cancel_requested"] = True
            current_job["keep_partial"] = False
        for j in queued_jobs:
            j["cancel_requested"] = True
            j["status"] = "cancelled"
        queued_jobs.clear()
    if not _watchdog_started:
        _watchdog_started = True
        timer = threading.Timer(force_after, lambda: os._exit(0))
        timer.daemon = True
        timer.start()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    _read_history()
    threading.Thread(target=_load_model_worker, daemon=True).start()
    threading.Thread(target=_generation_worker, daemon=True).start()
    try:
        yield
    finally:
        _request_shutdown(force_after=2.0)


app = FastAPI(title="Groova Studio", docs_url="/api/docs", lifespan=_lifespan)

# Shared state
state_lock = threading.Lock()
model_pipe: Any = None
model_status = "loading"  # loading | ready | error
model_error: str | None = None
model_load_sec: float | None = None
attn_backend = "unknown"
accel_info: dict[str, Any] = {"active_tier": "detecting", "notes": []}
gpu_name = "Unknown GPU"
abc_enabled = True
max_combined_length = MAX_COMBINED_LENGTH

job_queue: queue.Queue[dict[str, Any]] = queue.Queue()
current_job: dict[str, Any] | None = None
queued_jobs: list[dict[str, Any]] = []
history_lock = threading.Lock()
job_registry: dict[str, dict[str, Any]] = {}
_peaks_cache: dict[str, tuple[float, list[float]]] = {}


# Original MIT-licensed starter presets for Groova Studio.
PRESETS = [
    {
        "id": "midnight-synth",
        "label": "Midnight Synth-Pop",
        "category": "electronic",
        "bpm": 116,
        "mood": "Bright",
        "style_prompt": "Upbeat indie synth-pop at a steady 116 BPM with warm analog pads, punchy electronic drums, pulsing synth bass, sparkling arpeggios, and a clear female lead vocal with airy doubled harmonies on the chorus.",
        "lyrics": "[intro]\n\n[verse]\nStreetlights pool along the wet sidewalk\nHeadphones spinning past the corner block\nEvery traffic signal turns to green\nLike a frame from some old movie screen\n\n[chorus]\nLet the stereo carry us home\nWe do not need a map when the bassline rolls\nHands out in the midnight summer breeze\nSinging every note into the trees\n\n[outro]",
    },
    {
        "id": "rooftop-neosoul",
        "label": "Rooftop Neo-Soul",
        "category": "soul",
        "bpm": 86,
        "mood": "Warm",
        "style_prompt": "Laid-back neo-soul at 86 BPM with mellow electric piano chords, deep finger-plucked bass, crisp rimshots, and sparse clean guitar fills. Close, relaxed female lead vocals with soft background harmonies swelling in the chorus and warm studio room tone.",
        "lyrics": "[intro]\n\n[verse]\nEvening settles on the cedar deck\nString lights blinking by the kitchen step\nKettle humming slow behind the glass\nWatching all the orange clouds drift past\n\n[chorus]\nKeep this easy rhythm playing low\nNowhere urgent left for us to go\nLet the vinyl crackle fill the room\nHolding on to late July perfume\n\n[outro]",
    },
    {
        "id": "analog-noir",
        "label": "Analog Synth Noir",
        "category": "electronic",
        "bpm": 110,
        "mood": "Hypnotic",
        "style_prompt": "Atmospheric dark synth-rock at 110 BPM driven by hypnotic sequenced arpeggios, gritty analog bass, vintage drum machine hits, and subtle saturated electric guitar. Smoky, expressive female alto vocal with natural breaths, close-miked verses, and wide double-tracked chorus hooks.",
        "lyrics": "[intro]\n\n[verse]\nHarbor fog is rolling past the pier\nNeon letters flicker crystal clear\nRadio hums a station far away\nCounting down the seconds into gray\n\n[pre-chorus]\nHold the wire steady in your hand\nShadows move across the empty sand\n\n[chorus]\nStay awake until the beacon turns\nEvery signal on the horizon burns\nWe keep driving through the quiet dark\nChasing down a single silver spark\n\n[outro]",
    },
    {
        "id": "porch-folk",
        "label": "Acoustic Porch Folk",
        "category": "acoustic",
        "bpm": 82,
        "mood": "Intimate",
        "style_prompt": "Warm acoustic folk at 82 BPM starting with fingerpicked steel-string guitar and soft upright bass. Brushed snare and subtle mandolin brighten the chorus. Gentle, weathered male vocal delivered close and dry with natural wooden room ambience.",
        "lyrics": "[intro]\n\n[verse]\nPine cones resting on the gravel drive\nMorning kettle brings the house alive\nScreen door creaking open to the yard\nOld red pickup parked behind the barn\n\n[chorus]\nTake the winding lane below the ridge\nHear the creek beneath the timber bridge\nSimple chords and coffee on the sill\nEverything is steady on this hill\n\n[outro]",
    },
    {
        "id": "velvet-rnb",
        "label": "Velvet R&B",
        "category": "soul",
        "bpm": 92,
        "mood": "Smooth",
        "style_prompt": "Smooth modern R&B at 92 BPM featuring lush electric piano voicings, rounded sub-bass, swung hi-hats, and subtle finger snaps. Silky mid-range vocal with intimate whispered verses opening into layered harmonic swells on the refrain.",
        "lyrics": "[intro]\n\n[verse]\nRain streaks sliding down the taxi door\nAmber headlights painting up the floor\nHalf a smile before the signal fades\nQuiet jokes inside the midnight shade\n\n[chorus]\nSlow it down and stay right here with me\nLet the city drift out to the sea\nEvery heartbeat sitting in the groove\nNot a single thing we need to prove\n\n[outro]",
    },
    {
        "id": "brass-funk",
        "label": "Street Brass Funk",
        "category": "groove",
        "bpm": 100,
        "mood": "Energetic",
        "style_prompt": "Tight brass-driven funk at 100 BPM with crisp pocket drums, rubbery syncopated bass, choppy clavinet chords, and punchy horn stabs answering every phrase. Confident male lead vocal with rhythmic clipped verses and lively call-and-response chorus.",
        "lyrics": "[intro]\n\n[verse]\nStep into the alley when the snare snaps tight\nSneakers hitting pavement in the golden light\nBassman got the corner moving side to side\nHorns are rolling in like a sunny tide\n\n[chorus]\nLift it up and let the trumpet call\nBounce that groove along the brickyard wall\nEverybody clapping on the two and four\nOnce the band is swinging we want one round more\n\n[inst]\n\n[outro]",
    },
    {
        "id": "canyon-rock",
        "label": "Canyon Drive Rock",
        "category": "rock",
        "bpm": 124,
        "mood": "Driving",
        "style_prompt": "Midtempo alternative rock at a steady 124 BPM with clean chiming guitar opening into palm-muted verses, driving bass, crisp live snare, and wide overdriven guitars on the chorus. Natural mid-low male vocal moving from calm storytelling to a soaring final hook.",
        "lyrics": "[intro]\n\n[verse]\nDust clouds rising from the highway bend\nMilepost markers where the canyons end\nWindows rolled down to the desert air\nStatic humming like a quiet prayer\n\n[chorus]\nPush the needle past the yellow line\nLeave the heavy city far behind\nEngines ringing loud beneath the sky\nWide awake and watching shadows fly\n\n[outro]",
    },
    {
        "id": "diner-swing",
        "label": "Late Diner Swing",
        "category": "jazz",
        "bpm": 114,
        "mood": "Playful",
        "style_prompt": "Playful small-combo swing jazz at 114 BPM with nimble acoustic piano comping, walking upright bass, brushed snare, and warm clarinet lines weaving between phrases. Bright, conversational female mezzo vocal with cozy vintage club ambience.",
        "lyrics": "[intro]\n\n[verse]\nNeon coffee sign begins to buzz\nRecord skipping on the midnight fuzz\nPie tin shining on the chrome-edge seat\nSwinging softly to the jukebox beat\n\n[chorus]\nPour another cup and tap your shoe\nEvery stormy cloud can turn to blue\nWhen the upright walks and brushes slide\nEven rainy Tuesdays feel alright\n\n[outro]",
    },
    {
        "id": "coastal-bossa",
        "label": "Coastal Bossa Nova",
        "category": "jazz",
        "bpm": 122,
        "mood": "Breezy",
        "style_prompt": "Breezy acoustic bossa nova at 122 BPM with syncopated nylon-string guitar, feathered brushed drums, warm upright bass, and gentle flute counter-melodies. Soft, breathy female lead vocal with warm tape sheen and relaxed coastal room sound.",
        "lyrics": "[intro]\n\n[verse]\nSalt breeze slips beneath the linen drape\nSunlight sketches out the harbor shape\nFishing boats are bobbing near the quay\nAfternoon drifts quietly away\n\n[chorus]\nEasy tide is rolling off the pier\nEvery simple chord is crystal clear\nFootsteps fading soft along the sand\nAcoustic rhythm steady in our hands\n\n[outro]",
    },
    {
        "id": "lofi-study-inst",
        "label": "Lo-Fi Rhodes Instrumental",
        "category": "instrumental",
        "bpm": 90,
        "mood": "Calm",
        "style_prompt": "Pure instrumental, no vocals. Warm lo-fi jazz fusion at 90 BPM featuring dusty brushed drums, mellow Rhodes electric piano chords, deep upright bass, subtle tape flutter, and delicate bell accents in a cozy studio room.",
        "lyrics": "[instrumental]",
    },
    {
        "id": "post-rock-inst",
        "label": "Cinematic Post-Rock",
        "category": "instrumental",
        "bpm": 104,
        "mood": "Expansive",
        "style_prompt": "Pure instrumental, no vocals. Cinematic post-rock at 104 BPM opening with sparse delay-drenched clean electric guitar and soft felt piano, building gradually with tom-heavy drums, layered cello lines, and an expansive wall-of-sound climax fading into gentle tape hiss.",
        "lyrics": "[instrumental]",
    },
    {
        "id": "lantern-mandarin",
        "label": "Lantern Folk Ballad",
        "category": "acoustic",
        "bpm": 76,
        "mood": "Poetic",
        "style_prompt": "Gentle Mandarin folk ballad at 76 BPM with plucked acoustic guitar, soft bamboo flute melodies, warm string pad swells in the chorus, and a clear, intimate female vocal delivered at an unhurried tender pace.",
        "lyrics": "[intro]\n\n[verse]\n晚风轻轻拂过窗台\n街角灯火慢慢亮起来\n茶香飘散在旧屋里\n时间仿佛停在这一拍\n\n[chorus]\n慢一点走吧夜色温柔\n星光悄悄落在小巷口\n把今天的疲惫放下来\n留一点安静陪着以后\n\n[outro]",
    },
]


class GenerateRequest(BaseModel):
    title: str = Field(default="", max_length=120)
    style_prompt: str = Field(..., min_length=1, max_length=4000)
    lyrics: str = Field(..., min_length=1, max_length=12000)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    auto_duration: bool = Field(default=False)
    max_seconds: float = Field(default=60.0, ge=5.0, le=400.0)
    min_seconds: float = Field(default=1.6, ge=0.0, le=120.0)
    inference_timesteps: int = Field(default=40, ge=8, le=100)
    cfg_value: float = Field(default=1.5, ge=0.5, le=6.0)
    cot: bool = Field(default=False)
    abc_max_tokens: int = Field(default=3000, ge=256, le=8192)
    abc_temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    abc_top_p: float = Field(default=0.95, ge=0.1, le=1.0)
    use_cfg_zero_star: bool = Field(default=True)
    apg_switch_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    apg_eta: float = Field(default=0.0, ge=0.0, le=1.5)
    apg_momentum: float = Field(default=-0.5, ge=-1.0, le=0.5)
    apg_norm_threshold: float = Field(default=0.0, ge=0.0, le=5.0)


class TokenizeRequest(BaseModel):
    style_prompt: str = Field(default="", max_length=4000)
    lyrics: str = Field(default="", max_length=12000)
    auto_duration: bool = Field(default=False)
    max_seconds: float = Field(default=60.0, ge=5.0, le=400.0)
    cot: bool = Field(default=False)
    abc_max_tokens: int = Field(default=3000, ge=256, le=8192)


class HistoryPatchRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    favorite: bool | None = None
    notes: str | None = Field(default=None, max_length=2000)


def _read_history() -> list[dict[str, Any]]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    if HISTORY_FILE.exists():
        try:
            items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []
    return [it for it in items if (OUTPUTS_DIR / it.get("filename", "")).exists()]


def _save_history(items: list[dict[str, Any]]) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def _get_vram_info() -> dict[str, Any]:
    if shutdown_event.is_set():
        return {"gpu": gpu_name, "used_mb": None, "total_mb": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {"gpu": parts[0], "used_mb": int(parts[1]), "total_mb": int(parts[2])}
    except Exception:
        return {"gpu": gpu_name, "used_mb": None, "total_mb": None}


def _chunk_peaks(wav_chunk: Any, bars: int = 8) -> list[float]:
    try:
        t = wav_chunk.detach().float()
        if t.ndim == 3:
            t = t[0]
        mono = t.abs().mean(dim=0)
        n = mono.numel()
        if n == 0:
            return []
        step = max(1, n // bars)
        out: list[float] = []
        for i in range(0, n, step):
            seg = mono[i : i + step]
            if seg.numel() > 0:
                out.append(round(float(seg.max().item()), 4))
        return out[:bars]
    except Exception:
        return []


def _estimate_tokens_fallback(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    rest = len(text) - cjk
    return cjk + max(1, rest // 4) if text.strip() else 0


def _compute_token_budget(
    style_prompt: str,
    lyrics: str,
    max_seconds: float,
    cot: bool,
    abc_max_tokens: int,
    auto_duration: bool = False,
) -> dict[str, Any]:
    exact = False
    with state_lock:
        pipe = model_pipe
        limit = max_combined_length
    if pipe is not None and getattr(pipe, "model", None) is not None:
        try:
            tok = pipe.model.text_tokenizer
            style_ids = pipe.model._tokenize_style_prompt(style_prompt)
            lyrics_ids = tok.encode(lyrics).ids if lyrics else []
            if not lyrics_ids or lyrics_ids[0] != pipe.model.lyrics_start_token:
                lyrics_ids = [pipe.model.lyrics_start_token] + list(lyrics_ids)
            if lyrics_ids[-1] != pipe.model.lyrics_end_token:
                lyrics_ids = list(lyrics_ids) + [pipe.model.lyrics_end_token]
            style_tokens = len(style_ids)
            lyrics_tokens = len(lyrics_ids) + 1
            exact = True
        except Exception:
            style_tokens = _estimate_tokens_fallback(style_prompt) + 2
            lyrics_tokens = _estimate_tokens_fallback(lyrics) + 3
    else:
        style_tokens = _estimate_tokens_fallback(style_prompt) + 2
        lyrics_tokens = _estimate_tokens_fallback(lyrics) + 3

    abc_reserve = (abc_max_tokens + 2) if cot else 0
    if auto_duration:
        available = limit - style_tokens - lyrics_tokens - abc_reserve
        audio_patches = max(16, min(2500, available))
        overflow = available < 16
    else:
        audio_patches = max(16, min(2500, int(round(max_seconds / PATCH_SECONDS))))
        overflow = (style_tokens + lyrics_tokens + abc_reserve + audio_patches) > limit

    effective_max_seconds = round(audio_patches * PATCH_SECONDS, 1)
    total = style_tokens + lyrics_tokens + abc_reserve + audio_patches
    return {
        "exact": exact,
        "auto_duration": auto_duration,
        "style_tokens": style_tokens,
        "lyrics_tokens": lyrics_tokens,
        "abc_reserve": abc_reserve,
        "audio_patches": audio_patches,
        "effective_max_seconds": effective_max_seconds,
        "total": total,
        "max_length": limit,
        "overflow": overflow,
        "remaining": limit - total,
    }


def _load_model_worker() -> None:
    global model_pipe, model_status, model_error, model_load_sec, attn_backend, accel_info, gpu_name
    global abc_enabled, max_combined_length
    try:
        import torch
        from groova import GroovaMusic

        studio_str = str(STUDIO_DIR)
        if studio_str not in sys.path:
            sys.path.insert(0, studio_str)
        import accel

        caps = accel.detect_capabilities()
        if caps["cuda"]:
            gpu_name = caps["gpu_name"]
        attn_backend = caps["attn_backend"]
        backend_choice = accel.choose_groova_backend(caps)

        t0 = time.perf_counter()
        pipe = GroovaMusic(MODEL_DIR, backend=backend_choice)
        info = accel.apply_auto_optimizations(pipe, caps, backend_choice)
        elapsed = round(time.perf_counter() - t0, 2)
        with state_lock:
            model_pipe = pipe
            model_load_sec = elapsed
            model_status = "ready"
            model_error = None
            accel_info = info
            abc_enabled = bool(getattr(pipe.model.config, "abc_enabled", True))
            max_combined_length = int(getattr(pipe.model.config, "max_length", MAX_COMBINED_LENGTH))
        print(
            f"[Groova Studio] Model loaded in {elapsed}s "
            f"(accel={info['active_tier']}, attn={attn_backend}, gpu={gpu_name})",
            flush=True,
        )
    except Exception as exc:
        with state_lock:
            model_status = "error"
            model_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


def _compute_measured_rt(items: list[dict[str, Any]], active_tier: str) -> float | None:
    """Compute real median RT factor normalized to 40 steps from matching history runs."""
    samples: list[float] = []
    is_accel = active_tier in ("cudagraph", "compile", "sglang")
    for it in items:
        dur = it.get("duration_sec") or 0.0
        gt = it.get("gen_time_sec") or 0.0
        p = it.get("params") or {}
        steps = p.get("inference_timesteps") or 40
        tier = p.get("accel_tier")
        if dur < 20.0 or gt <= 0.0 or steps <= 0:
            continue
        if is_accel and tier not in ("cudagraph", "compile", "sglang"):
            continue
        if not is_accel and tier in ("cudagraph", "compile", "sglang"):
            continue
        rt_40 = (gt / dur) * (40.0 / float(steps))
        if 0.3 <= rt_40 <= 12.0:
            samples.append(rt_40)
    if not samples:
        return None
    samples.sort()
    return round(samples[len(samples) // 2], 2)


def _rolling_speed_rt(job: dict[str, Any], elapsed: float, audio_sec: float) -> float | None:
    """Steady-state sec-per-audio-sec using recent chunk timestamps (skips warmup chunk 0)."""
    hist = job.get("chunk_times") or []
    if len(hist) >= 3:
        window = hist[-7:]
        if window[0][0] == 0 and len(window) >= 3:
            window = window[1:]
        t0, a0 = window[0][1], window[0][2]
        t1, a1 = window[-1][1], window[-1][2]
        da = a1 - a0
        dt = t1 - t0
        if da >= 4.0 and dt > 0.5:
            return round(dt / da, 2)
    if audio_sec >= 8.0 and elapsed > 1.0:
        return round(elapsed / audio_sec, 2)
    return None


def _serialize_job(job: dict[str, Any], include_peaks: bool = True) -> dict[str, Any]:
    elapsed = job.get("elapsed_sec", 0.0)
    if job["status"] == "generating" and "started_at" in job:
        elapsed = round(time.perf_counter() - job["started_at"], 1)
    audio_sec = job.get("audio_sec_generated", 0.0)
    max_sec = job["req"]["max_seconds"]
    eta_sec = None
    speed_x_rt = None
    if job["status"] == "generating":
        speed_x_rt = _rolling_speed_rt(job, elapsed, audio_sec)
        if speed_x_rt is not None and not job["req"].get("auto_duration", False) and max_sec < 390:
            eta_sec = round(max(0.0, (max_sec - audio_sec) * speed_x_rt), 1)
    out = {
        "id": job["id"],
        "title": job["req"]["title"] or "Untitled Track",
        "status": job["status"],
        "stage": job.get("stage", "queued"),
        "elapsed_sec": elapsed,
        "eta_sec": eta_sec,
        "speed_x_rt": speed_x_rt,
        "audio_sec_generated": audio_sec,
        "max_seconds": max_sec,
        "chunks_done": job.get("chunks_done", 0),
        "message": job.get("message", ""),
        "result": job.get("result"),
        "error": job.get("error"),
        "abc_score": job.get("abc_score"),
        "abc_truncated": job.get("abc_truncated", False),
        "can_cancel": job["status"] in ("queued", "generating"),
        "has_preview": job.get("chunks_done", 0) > 0,
        "preview_url": f"/api/job/{job['id']}/preview.wav" if job.get("chunks_done", 0) > 0 else None,
        "seed": job["req"]["seed"],
        "auto_duration": job["req"].get("auto_duration", False),
        "cot": job["req"]["cot"],
        "inference_timesteps": job["req"]["inference_timesteps"],
        "cancel_requested": job.get("cancel_requested", False),
    }
    if include_peaks:
        out["peaks"] = job.get("peaks", [])
    return out


def _generation_worker() -> None:
    global current_job
    while True:
        job = job_queue.get()
        with state_lock:
            queued_jobs[:] = [j for j in queued_jobs if j["id"] != job["id"]]
            if job.get("cancel_requested"):
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["message"] = "Cancelled before starting."
                job_queue.task_done()
                continue
            current_job = job
            job["status"] = "generating"
            job["started_at"] = time.perf_counter()
            job["stage"] = "abc" if job["req"]["cot"] else "synthesizing"
            job["message"] = "Planning ABC score..." if job["req"]["cot"] else "Synthesizing audio patches..."

        chunks: list[Any] = []
        audio_sec_so_far = 0.0
        t0 = time.perf_counter()

        try:
            while True:
                with state_lock:
                    st = model_status
                    pipe = model_pipe
                    err = model_error
                    cancelled = job.get("cancel_requested", False)
                if cancelled:
                    raise InterruptedError("Cancelled while waiting for model")
                if st == "ready" and pipe is not None:
                    break
                if st == "error":
                    raise RuntimeError(f"Model failed to load: {err}")
                time.sleep(0.5)

            import torch
            from groova import Msvae

            req = job["req"]
            max_len = max(16, min(2500, int(round(req["max_seconds"] / PATCH_SECONDS))))
            min_len = max(0, min(max_len - 1, int(round(req["min_seconds"] / PATCH_SECONDS))))

            stream = pipe.model.generate_streaming(
                target_lyrics=req["lyrics"],
                natural_prompt=req["style_prompt"],
                streaming_chunk_seconds=4.0,
                seed=req["seed"],
                min_len=min_len,
                max_len=max_len,
                inference_timesteps=req["inference_timesteps"],
                cfg_value=req["cfg_value"],
                cot=req["cot"],
                abc_max_tokens=req["abc_max_tokens"],
                abc_temperature=req["abc_temperature"],
                abc_top_p=req["abc_top_p"],
                use_cfg_zero_star=req["use_cfg_zero_star"],
                apg_switch_ratio=req["apg_switch_ratio"],
                apg_eta=req["apg_eta"],
                apg_momentum=req["apg_momentum"],
                apg_norm_threshold=req["apg_norm_threshold"],
            )
            abc_captured = False
            was_cancelled = False
            keep_partial = False
            try:
                for idx, (wav_chunk, is_final) in enumerate(stream):
                    if not abc_captured and req["cot"] and getattr(pipe.model, "last_abc_tokens", None):
                        abc_captured = True
                        try:
                            abc_text = pipe.model.text_tokenizer.decode(pipe.model.last_abc_tokens)
                        except Exception:
                            abc_text = ""
                        with state_lock:
                            job["abc_score"] = abc_text
                            job["abc_truncated"] = bool(getattr(pipe.model, "last_abc_truncated", False))
                            job["stage"] = "synthesizing"

                    cpu_chunk = wav_chunk.detach().cpu()
                    chunks.append(cpu_chunk)
                    audio_sec_so_far += cpu_chunk.shape[-1] / float(Msvae.sample_rate)
                    new_peaks = _chunk_peaks(cpu_chunk, bars=8)
                    now_elapsed = round(time.perf_counter() - t0, 2)
                    with state_lock:
                        job["chunks"] = chunks
                        job["audio_sec_generated"] = round(audio_sec_so_far, 2)
                        job["chunks_done"] = idx + 1
                        job["stage"] = "synthesizing"
                        job["elapsed_sec"] = round(now_elapsed, 1)
                        ct = job.get("chunk_times")
                        if ct is None:
                            ct = []
                            job["chunk_times"] = ct
                        ct.append((idx, now_elapsed, audio_sec_so_far))
                        if len(ct) > 16:
                            del ct[:-16]
                        job["peaks"] = job.get("peaks", []) + new_peaks
                        job["message"] = f"Decoded {audio_sec_so_far:.1f}s of 48 kHz stereo audio..."
                        if job.get("cancel_requested"):
                            was_cancelled = True
                            keep_partial = bool(job.get("keep_partial", False))
                            break
            finally:
                stream.close()

            if was_cancelled and not keep_partial:
                with state_lock:
                    job["status"] = "cancelled"
                    job["stage"] = "cancelled"
                    job["elapsed_sec"] = round(time.perf_counter() - t0, 2)
                    job["message"] = f"Cancelled after {audio_sec_so_far:.1f}s."
                    job.pop("chunks", None)
                continue

            if not chunks:
                raise RuntimeError("Model returned no audio chunks.")

            with state_lock:
                job["stage"] = "saving"
                job["message"] = "Encoding 48 kHz stereo WAV..."

            full_wav = torch.cat(chunks, dim=-1)
            gen_time = round(time.perf_counter() - t0, 2)
            dur_sec = round(full_wav.shape[-1] / float(Msvae.sample_rate), 2)

            base_title = req["title"].strip() or f"Track {datetime.now().strftime('%H:%M')}"
            if was_cancelled and keep_partial:
                base_title = f"{base_title} (Partial)"
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", base_title).strip("_")[:40] or "groova_track"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{stamp}_{slug}_{req['seed']}.wav"
            out_path = OUTPUTS_DIR / filename
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            Msvae(Msvae.encode(full_wav, normalize=True)).save(out_path)

            entry = {
                "id": job["id"],
                "title": base_title,
                "filename": filename,
                "audio_url": f"/api/audio/{filename}",
                "style_prompt": req["style_prompt"],
                "lyrics": req["lyrics"],
                "seed": req["seed"],
                "duration_sec": dur_sec,
                "gen_time_sec": gen_time,
                "sample_rate": Msvae.sample_rate,
                "channels": Msvae.channels,
                "created_at": datetime.now(tz=timezone.utc).isoformat(),
                "favorite": False,
                "abc_score": job.get("abc_score"),
                "abc_truncated": job.get("abc_truncated", False),
                "params": {
                    "accel_tier": accel_info.get("active_tier"),
                    "auto_duration": req.get("auto_duration", False),
                    "max_seconds": req["max_seconds"],
                    "min_seconds": req["min_seconds"],
                    "inference_timesteps": req["inference_timesteps"],
                    "cfg_value": req["cfg_value"],
                    "cot": req["cot"],
                    "abc_max_tokens": req["abc_max_tokens"],
                    "abc_temperature": req["abc_temperature"],
                    "abc_top_p": req["abc_top_p"],
                    "use_cfg_zero_star": req["use_cfg_zero_star"],
                    "apg_switch_ratio": req["apg_switch_ratio"],
                    "apg_eta": req["apg_eta"],
                    "apg_momentum": req["apg_momentum"],
                    "apg_norm_threshold": req["apg_norm_threshold"],
                },
            }
            with history_lock:
                hist = _read_history()
                hist.insert(0, entry)
                _save_history(hist)

            with state_lock:
                job["status"] = "completed"
                job["stage"] = "done"
                job["result"] = entry
                job["elapsed_sec"] = gen_time
                job["message"] = (
                    f"Saved partial {dur_sec:.1f}s WAV in {gen_time:.1f}s."
                    if was_cancelled
                    else f"Ready. {dur_sec:.1f}s WAV saved in {gen_time:.1f}s."
                )
                job.pop("chunks", None)
        except InterruptedError:
            with state_lock:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["message"] = "Cancelled."
                job.pop("chunks", None)
        except Exception as exc:
            traceback.print_exc()
            with state_lock:
                job["status"] = "failed"
                job["stage"] = "error"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["message"] = f"Error: {exc}"
                job.pop("chunks", None)
        finally:
            with state_lock:
                current_job = None
            job_queue.task_done()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    with state_lock:
        cj = _serialize_job(current_job, include_peaks=True) if current_job else None
        qlist = [
            {
                "id": j["id"],
                "title": j["req"]["title"] or "Untitled Track",
                "max_seconds": j["req"]["max_seconds"],
                "inference_timesteps": j["req"]["inference_timesteps"],
                "seed": j["req"]["seed"],
                "cot": j["req"]["cot"],
            }
            for j in queued_jobs
        ]
        tier = accel_info.get("active_tier", "eager")
        with history_lock:
            measured_rt_40 = _compute_measured_rt(_read_history(), tier)
        return {
            "model_status": model_status,
            "model_error": model_error,
            "model_load_sec": model_load_sec,
            "attn_backend": attn_backend,
            "accel": accel_info,
            "measured_rt_40": measured_rt_40,
            "abc_enabled": abc_enabled,
            "max_length": max_combined_length,
            "patch_seconds": PATCH_SECONDS,
            "vram": _get_vram_info(),
            "current_job": cj,
            "queue_length": len(queued_jobs),
            "queued_jobs": qlist,
        }


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    return {"presets": PRESETS}


@app.post("/api/tokenize")
def api_tokenize(req: TokenizeRequest) -> dict[str, Any]:
    return _compute_token_budget(
        req.style_prompt,
        req.lyrics,
        req.max_seconds,
        req.cot,
        req.abc_max_tokens,
        auto_duration=req.auto_duration,
    )


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    seed = req.seed if req.seed is not None else random.randint(0, 2_147_483_647)
    req_dict = req.model_dump()
    req_dict["seed"] = seed
    budget = _compute_token_budget(
        req.style_prompt,
        req.lyrics,
        req.max_seconds,
        req.cot,
        req.abc_max_tokens,
        auto_duration=req.auto_duration,
    )
    if budget["overflow"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Combined context budget exceeded ({budget['total']} / {budget['max_length']}). "
                "Shorten lyrics, lower Max Duration, or reduce ABC Max Tokens."
            ),
        )
    if req.auto_duration:
        req_dict["max_seconds"] = budget["effective_max_seconds"]
        if req_dict["min_seconds"] >= req_dict["max_seconds"] - 1.0:
            req_dict["min_seconds"] = max(0.0, round(req_dict["max_seconds"] - 1.6, 1))
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "status": "queued",
        "stage": "queued",
        "req": req_dict,
        "audio_sec_generated": 0.0,
        "chunks_done": 0,
        "elapsed_sec": 0.0,
        "peaks": [],
        "abc_score": None,
        "abc_truncated": False,
        "cancel_requested": False,
        "keep_partial": False,
        "message": "Queued...",
        "result": None,
        "error": None,
    }
    with state_lock:
        job_registry[job_id] = job
        queued_jobs.append(job)
    job_queue.put(job)
    return {"job_id": job_id, "seed": seed, "status": "queued", "budget": budget}


@app.get("/api/job/{job_id}")
def api_job(job_id: str) -> dict[str, Any]:
    with state_lock:
        job = job_registry.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return _serialize_job(job, include_peaks=True)


@app.get("/api/job/{job_id}/preview.wav")
def api_job_preview(job_id: str) -> Response:
    with state_lock:
        job = job_registry.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        chunks = list(job.get("chunks") or [])
        result = job.get("result")
    if not chunks:
        if result and result.get("filename"):
            path = (OUTPUTS_DIR / result["filename"]).resolve()
            if path.exists():
                return FileResponse(path, media_type="audio/wav", filename=result["filename"])
        raise HTTPException(status_code=404, detail="No preview audio ready yet")
    import torch
    from groova import Msvae

    full = torch.cat(chunks, dim=-1)
    wav_bytes = Msvae(Msvae.encode(full, normalize=True)).to_wav_bytes()
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/job/{job_id}/cancel")
def api_job_cancel(job_id: str, keep: bool = Query(default=False)) -> dict[str, Any]:
    with state_lock:
        job = job_registry.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] not in ("queued", "generating"):
            return {"id": job_id, "status": job["status"], "message": "Job is already finished."}
        job["cancel_requested"] = True
        job["keep_partial"] = bool(keep)
        if job["status"] == "queued":
            queued_jobs[:] = [j for j in queued_jobs if j["id"] != job_id]
            job["status"] = "cancelled"
            job["stage"] = "cancelled"
            job["message"] = "Removed from queue."
        else:
            job["message"] = "Saving partial audio..." if keep else "Stopping after current chunk..."
        return {"id": job_id, "status": job["status"], "keep_partial": bool(keep)}


@app.get("/api/history")
def api_history() -> dict[str, Any]:
    with history_lock:
        return {"items": _read_history()}


@app.patch("/api/history/{item_id}")
def api_patch_history(item_id: str, patch: HistoryPatchRequest) -> dict[str, Any]:
    with history_lock:
        items = _read_history()
        target = next((it for it in items if it.get("id") == item_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Track not found")
        if patch.title is not None:
            clean = patch.title.strip()
            if clean:
                target["title"] = clean
        if patch.favorite is not None:
            target["favorite"] = bool(patch.favorite)
        if patch.notes is not None:
            target["notes"] = patch.notes
        _save_history(items)
        return {"item": target}


@app.delete("/api/history/{item_id}")
def api_delete_history(item_id: str) -> dict[str, Any]:
    with history_lock:
        items = _read_history()
        target = next((it for it in items if it.get("id") == item_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Track not found")
        items = [it for it in items if it.get("id") != item_id]
        _save_history(items)
        wav_path = OUTPUTS_DIR / target["filename"]
        if wav_path.exists() and wav_path.resolve().parent == OUTPUTS_DIR.resolve():
            try:
                wav_path.unlink()
            except Exception:
                pass
    return {"deleted": item_id}


@app.get("/api/audio/{filename}")
def api_audio(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (OUTPUTS_DIR / safe_name).resolve()
    if path.parent != OUTPUTS_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav", filename=safe_name)


@app.get("/api/audio/{filename}/peaks")
def api_audio_peaks(filename: str, bars: int = Query(default=128, ge=32, le=256)) -> dict[str, Any]:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (OUTPUTS_DIR / safe_name).resolve()
    if path.parent != OUTPUTS_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    mtime = path.stat().st_mtime
    cache_key = f"{safe_name}:{bars}"
    cached = _peaks_cache.get(cache_key)
    if cached and cached[0] == mtime:
        return {"peaks": cached[1]}

    import numpy as np

    with wave.open(str(path), "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)

    if n_frames == 0 or sampwidth != 2:
        return {"peaks": []}

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = np.abs(samples.reshape(-1, n_channels)).max(axis=1)
    else:
        samples = np.abs(samples)

    step = max(1, samples.size // bars)
    usable = samples[: step * bars]
    if usable.size == step * bars:
        peaks_arr = usable.reshape(bars, step).max(axis=1)
    else:
        peaks_arr = np.array([
            float(samples[i : i + step].max()) for i in range(0, samples.size, step)
        ][:bars], dtype=np.float32)

    max_p = float(peaks_arr.max()) if peaks_arr.size else 1.0
    norm = [round(float(v / max_p), 4) for v in peaks_arr] if max_p > 1e-6 else [0.0] * len(peaks_arr)
    _peaks_cache[cache_key] = (mtime, norm)
    return {"peaks": norm}


if __name__ == "__main__":
    import signal
    import uvicorn

    port = int(os.environ.get("GROOVA_PORT", "7860"))
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
        timeout_graceful_shutdown=2,
        timeout_keep_alive=3,
    )
    server = uvicorn.Server(config)

    def _on_signal(signum, frame):
        server.should_exit = True
        _request_shutdown(force_after=2.5)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    try:
        server.run()
    finally:
        _request_shutdown(force_after=1.0)
