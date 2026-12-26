"""
stt.py — offline speech-to-text module + WAV/PCM utilities for ai-live-orchestrator.

Supported local engines (selected via config.STT_ENGINE or per-request):
- faster_whisper: multi-model cache, strictly offline when config.STT_OFFLINE=True
  (passes local_files_only=True and resolves local CTranslate2 directories first).
- sherpa_onnx: optional local ONNX ASR adapter (e.g. GigaAM v3, Parakeet TDT,
  NeMo CTC, Paraformer) loaded from config.SHERPA_MODEL_DIR or a directory path
  passed as model_name. Zero hardcoded model filenames.

Design rules:
- Zero hardcoded paths, model families, or magic numbers (all from config.py).
- Self-contained WAV decode/encode/pad/anti-aliased resample (fixes broken
  `from pipeline import wav_to_float32` import from the legacy module).
- Thread-safe inference under a single lock so concurrent decodes cannot crash
  CTranslate2/ONNX sessions or starve the LLM/TTS CPU cores.
- Failed model loads are cached per (engine, model_key) so broken weights never
  stall repeated voice turns.
"""
from __future__ import annotations

import base64
import io
import re
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

import config

_ENGINE_ALIASES: dict[str, str] = {
    "faster_whisper": "faster_whisper",
    "faster-whisper": "faster_whisper",
    "whisper": "faster_whisper",
    "sherpa_onnx": "sherpa_onnx",
    "sherpa-onnx": "sherpa_onnx",
    "sherpa": "sherpa_onnx",
    "onnx": "sherpa_onnx",
    "gigaam": "sherpa_onnx",
    "parakeet": "sherpa_onnx",
    "none": "none",
    "off": "none",
    "disabled": "none",
}

_SUPPORTED_ENGINES = frozenset({"faster_whisper", "sherpa_onnx"})
_UINT8_CENTER = 128.0
_INT32_SCALE = 2147483648.0
_LOWPASS_MAX_TAPS = 31
_MIN_BASE64_PADDING_MOD = 4

# Optional weights file markers for local ONNX discovery (lowercase substrings)
_PREFERRED_QUANT_MARKER = "int8"
_TRANSDUCER_ROLES = ("encoder", "decoder", "joiner")
_TOKENS_FILENAMES = ("tokens.txt", "vocab.txt")

_models: dict[str, Any] = {}
_failed: dict[str, str] = {}
_lock = threading.Lock()


def normalize_engine(engine: str | None = None) -> str:
    """Resolve engine alias to canonical name."""
    raw = (config.STT_ENGINE if engine is None else engine) or ""
    key = raw.strip().lower()
    if not key:
        return "none"
    return _ENGINE_ALIASES.get(key, key)


def available(engine: str | None = None) -> bool:
    """Return True if the selected STT engine name is supported."""
    return normalize_engine(engine) in _SUPPORTED_ENGINES


def _resolve_model_name(model_name: str | None, engine: str) -> str:
    if model_name is not None and str(model_name).strip():
        return str(model_name).strip()
    if engine == "sherpa_onnx":
        return config.SHERPA_MODEL_DIR or str(config.STT_LOCAL_DIR)
    return config.STT_MODEL


def _cache_key(engine: str, model_name: str) -> str:
    return f"{engine}:{model_name.lower() if engine == 'faster_whisper' else model_name}"


def _resolve_language(language: str | None) -> str | None:
    raw = config.STT_LANG if language is None else language
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if not val or val == "auto":
        return None
    return val


def _b64_decoded_byte_len(b64: str) -> int:
    compact = re.sub(r"\s+", "", b64)
    if not compact:
        return 0
    pad = compact.count("=", max(0, len(compact) - 2))
    return max(0, (len(compact) * 3) // _MIN_BASE64_PADDING_MOD - pad)


# ── WAV / PCM utilities ──────────────────────────────────────────
def valid_audio_b64(b64: str | None) -> bool:
    """Check whether base64 payload is large enough to hold valid speech audio."""
    if not b64 or not isinstance(b64, str):
        return False
    return _b64_decoded_byte_len(b64) >= config.MIN_VALID_AUDIO_BYTES


def resample_audio(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 audio with simple windowed-sinc low-pass on downsample."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return arr

    work = arr
    if src_rate > dst_rate:
        cutoff = 0.45 * (dst_rate / float(src_rate))
        taps = min(_LOWPASS_MAX_TAPS, max(5, int(round(src_rate / float(dst_rate))) * 4 + 1))
        if taps % 2 == 0:
            taps += 1
        half = taps // 2
        n = np.arange(-half, half + 1, dtype=np.float32)
        kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * n)
        window = np.hanning(taps).astype(np.float32)
        kernel *= window
        k_sum = float(np.sum(kernel))
        if k_sum > 0.0:
            kernel /= k_sum
        if work.size >= taps:
            work = np.convolve(work, kernel, mode="same").astype(np.float32)

    dst_len = max(1, int(round(work.size * float(dst_rate) / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=work.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=dst_len, dtype=np.float32)
    return np.interp(x_new, x_old, work).astype(np.float32)


def _normalize_audio_array(audio_f32: np.ndarray, sample_rate: int | None = None) -> np.ndarray:
    arr = np.asarray(audio_f32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / config.INT16_SCALE
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / _INT32_SCALE
    elif arr.dtype == np.uint8:
        arr = (arr.astype(np.float32) - _UINT8_CENTER) / _UINT8_CENTER
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)

    src_rate = config.AUDIO_TARGET_SAMPLE_RATE if sample_rate is None else int(sample_rate)
    if src_rate != config.AUDIO_TARGET_SAMPLE_RATE:
        arr = resample_audio(arr, src_rate, config.AUDIO_TARGET_SAMPLE_RATE)
    return np.ascontiguousarray(arr, dtype=np.float32)


def wav_to_float32(b64: str, target_rate: int | None = None) -> np.ndarray:
    """Decode base64 WAV (8/16/32-bit PCM, mono/multi-channel) to mono float32."""
    raw = base64.b64decode(b64)
    dst_rate = config.AUDIO_TARGET_SAMPLE_RATE if target_rate is None else int(target_rate)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if not frames:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - _UINT8_CENTER) / _UINT8_CENTER
    elif sampwidth == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / config.INT16_SCALE
    elif sampwidth == 4:
        pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / _INT32_SCALE
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        usable = (pcm.size // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1, dtype=np.float32)

    if framerate != dst_rate:
        pcm = resample_audio(pcm, framerate, dst_rate)
    return np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32)


def float32_to_wav_b64(samples: np.ndarray, sample_rate: int | None = None) -> str:
    """Encode mono float32 audio into base64 16-bit PCM WAV."""
    rate = config.AUDIO_TARGET_SAMPLE_RATE if sample_rate is None else int(sample_rate)
    arr = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm_i16 = (arr * config.INT16_MAX).clip(config.INT16_MIN, config.INT16_MAX).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(config.AUDIO_CHANNELS)
        wf.setsampwidth(config.AUDIO_SAMPLE_WIDTH_BYTES)
        wf.setframerate(rate)
        wf.writeframes(pcm_i16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pad_tail_silence_b64(b64: str, seconds: float | None = None) -> str:
    """Append trailing silence to a base64 WAV so final syllables are not clipped."""
    pad_s = config.AUDIO_TAIL_PAD_SECONDS if seconds is None else max(0.0, float(seconds))
    if pad_s <= 0.0:
        return b64
    raw = base64.b64decode(b64)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    pad_frames = int(round(pad_s * params.framerate))
    if pad_frames <= 0:
        return b64
    silence = b"\x00" * (params.sampwidth * params.nchannels * pad_frames)
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(frames + silence)
    return base64.b64encode(out.getvalue()).decode("ascii")


def decode_wav_b64_list(b64s: list[str], target_rate: int | None = None) -> np.ndarray | None:
    """Decode and concatenate a list of base64 WAV chunks; skip corrupt clips."""
    parts: list[np.ndarray] = []
    for item in b64s:
        if not item:
            continue
        try:
            arr = wav_to_float32(item, target_rate=target_rate)
            if arr.size > 0:
                parts.append(arr)
        except Exception as exc:
            print(f"[STT] skipping invalid WAV chunk: {exc}")
    if not parts:
        return None
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


# ── local model discovery & loaders ──────────────────────────────
def _resolve_local_dir(name: str) -> Path | None:
    candidate = Path(name).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    rel = (config.PROJECT_ROOT / name).resolve()
    if rel.is_dir():
        return rel
    in_stt_dir = (config.STT_LOCAL_DIR / name).resolve()
    if in_stt_dir.is_dir():
        return in_stt_dir
    return None


def _pick_onnx_file(files: list[Path], role: str | None = None) -> Path | None:
    candidates = files
    if role:
        matched = [p for p in files if role in p.name.lower()]
        if not matched:
            return None
        candidates = matched
    int8_matches = [p for p in candidates if _PREFERRED_QUANT_MARKER in p.name.lower()]
    chosen = sorted(int8_matches or candidates, key=lambda p: p.name.lower())
    return chosen[0] if chosen else None


def _find_tokens_file(model_dir: Path) -> Path | None:
    for fname in _TOKENS_FILENAMES:
        direct = model_dir / fname
        if direct.is_file():
            return direct
    matches = sorted(model_dir.glob("*tokens*.txt"))
    return matches[0] if matches else None


def _load_faster_whisper(model_name: str) -> Any:
    from faster_whisper import WhisperModel

    local_dir = _resolve_local_dir(model_name)
    use_target = str(local_dir) if local_dir is not None else model_name
    kwargs: dict[str, Any] = {
        "device": config.STT_DEVICE,
        "compute_type": config.STT_COMPUTE_TYPE,
        "cpu_threads": max(1, config.STT_THREADS),
    }
    if local_dir is None and config.STT_OFFLINE:
        kwargs["local_files_only"] = True

    print(
        f"🎙 Loading STT faster-whisper | model={use_target} "
        f"| device={config.STT_DEVICE} compute={config.STT_COMPUTE_TYPE} "
        f"offline={config.STT_OFFLINE}"
    )
    model = WhisperModel(use_target, **kwargs)
    return ("faster_whisper", model)


def _load_sherpa_onnx(model_name: str) -> Any:
    import sherpa_onnx

    model_dir = _resolve_local_dir(model_name)
    if model_dir is None:
        raise FileNotFoundError(
            f"Local sherpa-onnx model directory not found: {model_name!r}. "
            "Set SHERPA_MODEL_DIR to a directory with .onnx files and tokens.txt."
        )
    tokens = _find_tokens_file(model_dir)
    if tokens is None:
        raise FileNotFoundError(f"tokens.txt not found inside {model_dir}")

    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found inside {model_dir}")

    enc = _pick_onnx_file(onnx_files, "encoder")
    dec = _pick_onnx_file(onnx_files, "decoder")
    join = _pick_onnx_file(onnx_files, "joiner")

    declared_type = (config.SHERPA_MODEL_TYPE or "auto").strip().lower()
    if declared_type == "auto":
        if enc and dec and join:
            model_type = "transducer"
        elif any("paraformer" in p.name.lower() for p in onnx_files):
            model_type = "paraformer"
        else:
            model_type = "nemo_ctc"
    else:
        model_type = declared_type

    common_kwargs: dict[str, Any] = {
        "tokens": str(tokens),
        "num_threads": max(1, config.STT_THREADS),
        "sample_rate": config.AUDIO_TARGET_SAMPLE_RATE,
        "provider": config.SHERPA_PROVIDER,
    }

    print(
        f"🎙 Loading STT sherpa-onnx | type={model_type} dir={model_dir} "
        f"| provider={config.SHERPA_PROVIDER} threads={config.STT_THREADS}"
    )
    if model_type == "transducer":
        if not (enc and dec and join):
            raise FileNotFoundError(
                f"Transducer requires encoder/decoder/joiner .onnx files in {model_dir}"
            )
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(enc),
            decoder=str(dec),
            joiner=str(join),
            **common_kwargs,
        )
    elif model_type == "paraformer":
        model_file = _pick_onnx_file(onnx_files, "paraformer") or _pick_onnx_file(onnx_files, "model") or _pick_onnx_file(onnx_files)
        if model_file is None:
            raise FileNotFoundError(f"Paraformer .onnx file not found in {model_dir}")
        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_file),
            **common_kwargs,
        )
    elif model_type == "nemo_ctc":
        model_file = _pick_onnx_file(onnx_files, "ctc") or _pick_onnx_file(onnx_files, "model") or _pick_onnx_file(onnx_files)
        if model_file is None:
            raise FileNotFoundError(f"NeMo CTC .onnx file not found in {model_dir}")
        recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(model_file),
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported SHERPA_MODEL_TYPE={model_type!r}")

    return ("sherpa_onnx", recognizer)


def get_model(model_name: str | None = None, engine: str | None = None) -> Any | None:
    """Lazy-load and cache an offline STT backend. Returns None on failure."""
    eng = normalize_engine(engine)
    if eng not in _SUPPORTED_ENGINES:
        return None
    name = _resolve_model_name(model_name, eng)
    if not name:
        return None
    key = _cache_key(eng, name)

    with _lock:
        if key in _models:
            return _models[key]
        if key in _failed:
            return None

    try:
        loaded = _load_faster_whisper(name) if eng == "faster_whisper" else _load_sherpa_onnx(name)
        print(f"✅ Server STT ready: {key}")
        with _lock:
            _models[key] = loaded
        return loaded
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print(f"⚠️ STT unavailable ({key}): {err}")
        with _lock:
            _failed[key] = err
        return None


def clear_failures() -> None:
    """Clear remembered load failures (useful after adding local model files)."""
    with _lock:
        _failed.clear()


def preload(model_name: str | None = None, engine: str | None = None) -> None:
    """Warm up the default STT model on a daemon thread if enabled in config."""
    if not config.STT_PRELOAD or not available(engine):
        return
    threading.Thread(
        target=get_model,
        args=(model_name, engine),
        daemon=True,
        name="stt-preload",
    ).start()


def transcribe(
    audio_f32: np.ndarray | None,
    model_name: str | None = None,
    *,
    engine: str | None = None,
    language: str | None = None,
    sample_rate: int | None = None,
) -> str:
    """Transcribe mono/multi-channel audio to text. Returns '' on silence or failure."""
    eng = normalize_engine(engine)
    if eng not in _SUPPORTED_ENGINES or audio_f32 is None:
        return ""
    norm = _normalize_audio_array(audio_f32, sample_rate=sample_rate)
    if norm.size < config.STT_MIN_SAMPLES:
        return ""

    loaded = get_model(model_name, engine=eng)
    if loaded is None:
        return ""

    kind, backend = loaded
    lang = _resolve_language(language)
    try:
        with _lock:
            if kind == "faster_whisper":
                kwargs: dict[str, Any] = {
                    "language": lang,
                    "beam_size": max(1, config.STT_BEAM_SIZE),
                    "vad_filter": config.STT_VAD_ENABLE,
                    "condition_on_previous_text": False,
                }
                if config.STT_VAD_ENABLE:
                    kwargs["vad_parameters"] = {
                        "min_silence_duration_ms": max(0, config.STT_VAD_SILENCE_MS)
                    }
                segments, _info = backend.transcribe(norm, **kwargs)
                return " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()

            stream = backend.create_stream()
            stream.accept_waveform(config.AUDIO_TARGET_SAMPLE_RATE, norm)
            backend.decode_stream(stream)
            return str(getattr(stream.result, "text", "") or "").strip()
    except Exception as exc:
        print(f"[STT] transcription failed ({kind}): {exc}")
        return ""


def transcribe_wav_b64(
    b64: str | None,
    model_name: str | None = None,
    *,
    engine: str | None = None,
    language: str | None = None,
) -> str:
    """Decode one base64 WAV clip and transcribe it."""
    if not valid_audio_b64(b64):
        return ""
    try:
        audio = wav_to_float32(str(b64))
    except Exception as exc:
        print(f"[STT] WAV decode failed: {exc}")
        return ""
    return transcribe(audio, model_name=model_name, engine=engine, language=language)


def transcribe_wav_list(
    b64s: list[str],
    model_name: str | None = None,
    *,
    engine: str | None = None,
    language: str | None = None,
) -> str:
    """Decode, concatenate, and transcribe multiple base64 WAV chunks."""
    if not b64s:
        return ""
    audio = decode_wav_b64_list(b64s)
    if audio is None:
        return ""
    return transcribe(audio, model_name=model_name, engine=engine, language=language)


def list_local_models() -> list[str]:
    """List local directories in STT_LOCAL_DIR that look like offline STT models."""
    out: list[str] = []
    if config.STT_LOCAL_DIR.is_dir():
        for entry in sorted(config.STT_LOCAL_DIR.iterdir()):
            if entry.is_dir():
                out.append(entry.name)
    return out


def status() -> dict[str, Any]:
    """Diagnostic snapshot exposed via /api/status."""
    eng = normalize_engine()
    sherpa_dir_ready = bool(config.SHERPA_MODEL_DIR and Path(config.SHERPA_MODEL_DIR).expanduser().is_dir())
    with _lock:
        loaded = sorted(_models.keys())
        failed = dict(_failed)
    return {
        "engine": eng,
        "default_model": config.STT_MODEL,
        "language": config.STT_LANG or "auto",
        "offline": config.STT_OFFLINE,
        "loaded_models": loaded,
        "failed_models": failed,
        "local_models": list_local_models(),
        "sherpa_model_dir_ready": sherpa_dir_ready,
    }
