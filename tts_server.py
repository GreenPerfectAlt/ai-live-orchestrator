"""
tts_server.py — standalone OpenAI-compatible HTTP TTS server (e.g. for xiaozhi-server).

Refactored to eliminate duplication and follow project conventions:
- Single source of truth: reads defaults, paths, bounds, and offline flags
  from config.py (zero hardcoded paths, models, speakers, or magic numbers).
- Reuses tts_silero.py (and optionally tts.py / Supertonic) directly instead
  of duplicating SileroBackend (inherits strict offline mode, WSOLA
  pitch-preserving speed, dynamic per-call speaker/speed/sample_rate,
  speakable-text guard, and safe float32 renormalization).
- Proper FastAPI lifespan startup (never blocks on import), non-blocking
  asyncio.to_thread synthesis, strict /health readiness (200 ok / 503 degraded),
  OpenAI-compatible /v1/models, /v1/audio/voices, and /v1/audio/speech endpoints,
  optional Bearer auth via TTS_SERVER_API_KEY, and stdlib WAV/PCM encoding
  (soundfile is only needed for optional flac/ogg output).
"""
from __future__ import annotations

import asyncio
import hmac
import io
import threading
import wave
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import config

try:
    import soundfile as _sf
except Exception:  # pragma: no cover — optional dependency
    _sf = None

try:
    import tts_silero as _silero_mod

    _SILERO_IMPORT_ERR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _silero_mod = None
    _SILERO_IMPORT_ERR = exc

try:
    import tts as _supertonic_mod

    _SUPERTONIC_IMPORT_ERR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _supertonic_mod = None
    _SUPERTONIC_IMPORT_ERR = exc


# ── server settings (env-driven via config helpers) ──────────────────────────
TTS_SERVER_HOST = config.env_str("TTS_SERVER_HOST", "127.0.0.1")
TTS_SERVER_PORT = config.env_int("TTS_SERVER_PORT", 8880)
TTS_SERVER_API_KEY = config.env_str("TTS_SERVER_API_KEY", "")
TTS_SERVER_LOG_LEVEL = config.env_str("TTS_SERVER_LOG_LEVEL", config.UVICORN_LOG_LEVEL)
TTS_SERVER_DEFAULT_ENGINE = config.env_str("TTS_SERVER_ENGINE", "silero").lower()
TTS_SERVER_PRELOAD = config.env_bool("TTS_SERVER_PRELOAD", True)
TTS_SERVER_MAX_INPUT_CHARS = config.env_int("TTS_SERVER_MAX_INPUT_CHARS", 4000)
TTS_SERVER_EMPTY_SILENCE_MS = config.env_int("TTS_SERVER_EMPTY_SILENCE_MS", 60)

_SILERO_ALIASES = frozenset({"silero", "silero_ru", "silero-ru", "ru"})
_SUPERTONIC_ALIASES = frozenset({"supertonic", "supertonic3", "supertonic-3", "onnx"})
_GENERIC_OPENAI_MODELS = frozenset({"", "tts-1", "tts-1-hd", "gpt-4o-mini-tts", "default", "local"})
_SUPPORTED_STDLIB_FORMATS = frozenset({"wav", "pcm"})
_SUPPORTED_SF_FORMATS = frozenset({"flac", "ogg"})


class SpeechRequest(BaseModel):
    input: str = ""
    model: str = ""
    voice: str | None = None
    speaker: str | None = None
    speed: float | None = None
    sample_rate: int | None = None
    response_format: str = "wav"
    engine: str | None = None
    lang: str | None = None
    total_steps: int | None = None


# ── thread-safe backend cache ────────────────────────────────────────────────
_backends: dict[str, Any] = {}
_state_lock = threading.Lock()
_load_locks: dict[str, threading.Lock] = {}
_load_errors: dict[str, str] = {}


def _normalize_engine(raw: str | None) -> str:
    val = (raw or TTS_SERVER_DEFAULT_ENGINE or "silero").strip().lower()
    if val in _SUPERTONIC_ALIASES:
        return "supertonic"
    return "silero"


def resolve_engine_and_model(
    raw_model: str | None = None,
    raw_engine: str | None = None,
) -> tuple[str, str]:
    """Map OpenAI / alias model names cleanly to (engine, model_id)."""
    model = str(raw_model or "").strip()
    low_model = model.lower()

    if raw_engine and raw_engine.strip():
        engine = _normalize_engine(raw_engine)
    elif low_model in _SUPERTONIC_ALIASES or low_model.startswith("supertonic"):
        engine = "supertonic"
    elif low_model in _SILERO_ALIASES or low_model.startswith(("silero-", "silero_")):
        engine = "silero"
    else:
        engine = _normalize_engine(TTS_SERVER_DEFAULT_ENGINE)

    if engine == "supertonic":
        if low_model in _GENERIC_OPENAI_MODELS or low_model in _SUPERTONIC_ALIASES or low_model in _SILERO_ALIASES:
            return engine, config.SUPERTONIC_MODEL
        return engine, model

    if low_model in _GENERIC_OPENAI_MODELS or low_model in _SILERO_ALIASES or low_model in _SUPERTONIC_ALIASES:
        return engine, config.SILERO_MODEL
    for prefix in ("silero-", "silero_"):
        if low_model.startswith(prefix):
            stripped = model[len(prefix):].strip()
            return engine, stripped or config.SILERO_MODEL
    return engine, model


def _cache_key(engine: str, model_id: str) -> str:
    return f"{engine}:{model_id}"


def _get_load_lock(key: str) -> threading.Lock:
    with _state_lock:
        lock = _load_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _load_locks[key] = lock
        return lock


def get_backend(engine: str, model_id: str) -> Any:
    """Load once and cache backend per (engine, model_id)."""
    key = _cache_key(engine, model_id)
    with _state_lock:
        existing = _backends.get(key)
        if existing is not None:
            return existing

    lock = _get_load_lock(key)
    with lock:
        with _state_lock:
            existing = _backends.get(key)
            if existing is not None:
                return existing
        try:
            if engine == "silero":
                if _silero_mod is None:
                    raise RuntimeError(f"Silero backend unavailable: {_SILERO_IMPORT_ERR}")
                backend = _silero_mod.load(
                    model_id=model_id,
                    speaker=config.SILERO_SPEAKER,
                    sample_rate=config.SILERO_SAMPLE_RATE,
                    speed=config.SILERO_SPEED,
                )
            else:
                if _supertonic_mod is None:
                    raise RuntimeError(f"Supertonic backend unavailable: {_SUPERTONIC_IMPORT_ERR}")
                backend = _supertonic_mod.load(
                    model_id=model_id,
                    lang=config.SUPERTONIC_LANG,
                    voice=config.SUPERTONIC_VOICE,
                    speed=config.SUPERTONIC_SPEED,
                    total_steps=config.SUPERTONIC_STEPS,
                )
        except Exception as exc:
            with _state_lock:
                _load_errors[key] = f"{type(exc).__name__}: {exc}"
            raise

        with _state_lock:
            _backends[key] = backend
            _load_errors.pop(key, None)
        return backend


def synthesize_request(
    backend: Any,
    engine: str,
    text: str,
    req: SpeechRequest,
) -> tuple[np.ndarray, int, str]:
    """Run synthesis with dynamic per-request parameters."""
    requested_voice = req.voice if req.voice is not None else req.speaker
    if engine == "silero":
        eff_voice = (
            backend.resolve_speaker(requested_voice)
            if hasattr(backend, "resolve_speaker")
            else (requested_voice or config.SILERO_SPEAKER)
        )
        pcm, sr = backend.synthesize(
            text,
            speaker=eff_voice,
            speed=req.speed,
            sample_rate=req.sample_rate,
        )
        return pcm, sr, str(eff_voice)

    eff_voice = (
        backend.resolve_voice(requested_voice)
        if hasattr(backend, "resolve_voice")
        else (requested_voice or config.SUPERTONIC_VOICE)
    )
    pcm, sr = backend.synthesize(
        text,
        voice=eff_voice,
        speed=req.speed,
        lang=req.lang,
        total_steps=req.total_steps,
    )
    return pcm, sr, str(eff_voice)


def _float32_to_int16(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int16)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return (arr * config.INT16_MAX).clip(config.INT16_MIN, config.INT16_MAX).astype(np.int16)


def _encode_audio(audio: np.ndarray, sample_rate: int, response_format: str) -> tuple[bytes, str, bool]:
    """Encode mono float32 PCM into requested format without mandatory soundfile."""
    fmt = (response_format or "wav").strip().lower()
    is_empty = audio.size == 0
    if is_empty:
        silence_samples = max(1, (sample_rate * max(1, TTS_SERVER_EMPTY_SILENCE_MS)) // 1000)
        work = np.zeros(silence_samples, dtype=np.float32)
    else:
        work = audio

    if fmt == "pcm":
        return _float32_to_int16(work).tobytes(), "audio/pcm", is_empty

    if fmt == "wav":
        pcm_i16 = _float32_to_int16(work)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(config.AUDIO_CHANNELS)
            wf.setsampwidth(config.AUDIO_SAMPLE_WIDTH_BYTES)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_i16.tobytes())
        return buf.getvalue(), "audio/wav", is_empty

    if fmt in _SUPPORTED_SF_FORMATS:
        if _sf is None:
            raise HTTPException(
                status_code=400,
                detail=f"Format {fmt!r} requires optional package 'soundfile'. Supported without it: wav, pcm.",
            )
        buf = io.BytesIO()
        _sf.write(buf, np.clip(work, -1.0, 1.0), int(sample_rate), format=fmt.upper())
        mime = "audio/flac" if fmt == "flac" else "audio/ogg"
        return buf.getvalue(), mime, is_empty

    supported = sorted(_SUPPORTED_STDLIB_FORMATS | (_SUPPORTED_SF_FORMATS if _sf is not None else frozenset()))
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported response_format={fmt!r}. Supported: {', '.join(supported)}.",
    )


def _check_auth(authorization: str | None) -> None:
    if not TTS_SERVER_API_KEY:
        return
    expected = f"Bearer {TTS_SERVER_API_KEY}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _default_engine_and_model() -> tuple[str, str]:
    return resolve_engine_and_model("", TTS_SERVER_DEFAULT_ENGINE)


# ── FastAPI lifespan & routes ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine, model_id = _default_engine_and_model()
    if TTS_SERVER_PRELOAD:
        try:
            await asyncio.to_thread(get_backend, engine, model_id)
        except Exception as exc:
            print(f"[TTS-SERVER] Preload failed ({engine}:{model_id}): {exc}", flush=True)
    yield


app = FastAPI(title="ai-live-orchestrator TTS Server", lifespan=lifespan)


@app.get("/health")
async def health() -> JSONResponse:
    def_engine, def_model = _default_engine_and_model()
    def_key = _cache_key(def_engine, def_model)
    with _state_lock:
        loaded = sorted(_backends.keys())
        errors = dict(_load_errors)

    def_ready = def_key in loaded or (not TTS_SERVER_PRELOAD and (
        (_silero_mod is not None) if def_engine == "silero" else (_supertonic_mod is not None)
    ))
    status_code = 200 if def_ready else 503
    payload: dict[str, Any] = {
        "status": "ok" if def_ready else "degraded",
        "engine": def_engine,
        "model": def_model,
        "loaded": loaded,
        "errors": errors,
        "offline": config.OFFLINE_MODE,
        "silero_available": _silero_mod is not None,
        "supertonic_available": _supertonic_mod is not None,
    }
    return JSONResponse(content=payload, status_code=status_code)


@app.get("/v1/models")
async def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    items: list[dict[str, Any]] = []
    if _silero_mod is not None:
        local_silero = _silero_mod.list_local_models()
        seen: set[str] = set()
        for name in [config.SILERO_MODEL, *(p[:-3] if p.endswith(".pt") else p for p in local_silero)]:
            if not name or name in seen:
                continue
            seen.add(name)
            items.append({"id": f"silero-{name}", "object": "model", "owned_by": "local-silero"})
    if _supertonic_mod is not None:
        items.append({"id": config.SUPERTONIC_MODEL, "object": "model", "owned_by": "local-supertonic"})
    return {"object": "list", "data": items}


@app.get("/v1/audio/voices")
async def list_voices(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    with _state_lock:
        loaded_info = {k: v.info() for k, v in _backends.items() if hasattr(v, "info")}
    return {
        "default_engine": _default_engine_and_model()[0],
        "silero": {
            "available": _silero_mod is not None,
            "default_model": config.SILERO_MODEL,
            "default_speaker": config.SILERO_SPEAKER,
            "speakers": list(config.SILERO_ALLOWED_SPEAKERS),
            "sample_rates": list(config.SILERO_ALLOWED_SAMPLE_RATES),
            "local_models": _silero_mod.list_local_models() if _silero_mod is not None else [],
        },
        "supertonic": {
            "available": _supertonic_mod is not None,
            "default_model": config.SUPERTONIC_MODEL,
            "default_voice": config.SUPERTONIC_VOICE,
            "local_voices": _supertonic_mod.list_local_voices() if _supertonic_mod is not None else [],
        },
        "loaded": loaded_info,
    }


@app.post("/v1/audio/speech")
async def create_speech(
    req: SpeechRequest,
    authorization: str | None = Header(default=None),
) -> Response:
    """OpenAI-compatible TTS endpoint with dynamic voice/speed/sample_rate."""
    _check_auth(authorization)
    text = (req.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided in 'input'.")
    if len(text) > TTS_SERVER_MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Input too long ({len(text)} > {TTS_SERVER_MAX_INPUT_CHARS} chars).",
        )

    engine, model_id = resolve_engine_and_model(req.model, req.engine)
    fmt = (req.response_format or "wav").strip().lower()
    if fmt not in _SUPPORTED_STDLIB_FORMATS and fmt not in _SUPPORTED_SF_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format={fmt!r}.")
    if fmt in _SUPPORTED_SF_FORMATS and _sf is None:
        raise HTTPException(
            status_code=400,
            detail=f"Format {fmt!r} requires optional package 'soundfile'. Supported without it: wav, pcm.",
        )

    try:
        backend = await asyncio.to_thread(get_backend, engine, model_id)
        audio, actual_sr, eff_voice = await asyncio.to_thread(
            synthesize_request, backend, engine, text, req
        )
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {exc}") from exc

    payload, media_type, is_empty = _encode_audio(audio, actual_sr, fmt)
    headers = {
        "Content-Length": str(len(payload)),
        "X-TTS-Engine": engine,
        "X-TTS-Model": model_id,
        "X-TTS-Voice": eff_voice,
        "X-TTS-Sample-Rate": str(actual_sr),
    }
    if is_empty:
        headers["X-TTS-Empty"] = "1"

    return Response(content=payload, media_type=media_type, headers=headers)


if __name__ == "__main__":
    print(f"🚀 Starting TTS server on http://{TTS_SERVER_HOST}:{TTS_SERVER_PORT}")
    print(f"   Default engine: {TTS_SERVER_DEFAULT_ENGINE} | offline={config.OFFLINE_MODE}")
    print("   Endpoints: POST /v1/audio/speech | GET /v1/models | GET /v1/audio/voices | GET /health")
    uvicorn.run(
        app,
        host=TTS_SERVER_HOST,
        port=TTS_SERVER_PORT,
        log_level=TTS_SERVER_LOG_LEVEL,
    )
