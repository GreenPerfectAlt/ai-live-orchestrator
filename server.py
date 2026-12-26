"""
server.py — FastAPI + WebSocket orchestrator for ai-live-orchestrator.

Built directly on top of the refactored project modules (zero duplication):
- config.py       — single source of truth for env settings, paths, bounds, flags
- llama_client.py — OpenAI-compatible local LLM client, live /props capabilities,
                    per-request thinking toggle, boundary-safe StreamingThinkFilter
- stt.py          — offline faster-whisper / sherpa-onnx STT + WAV/PCM utilities
- tts_silero.py   — offline Silero TTS with dynamic per-call speaker/speed/rate
- tts.py          — offline Supertonic TTS with dynamic per-call voice/speed/lang/steps
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import llama_client
import stt

try:
    import tts as _supertonic_mod

    TTS_SUPERTONIC_ERR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _supertonic_mod = None
    TTS_SUPERTONIC_ERR = exc

try:
    import tts_silero as _silero_mod

    TTS_SILERO_ERR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _silero_mod = None
    TTS_SILERO_ERR = exc


# ── regexes & constants ───────────────────────────────────────────────────
_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.!?,;:…])")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?…])(?:\s+|$)|\n+")
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U00002600-\U000026FF]+"
)
_CLAUSE_SEPARATORS = (", ", "; ", ": ", " — ", " - ")
_CANCELLED_HISTORY_MAX = 256
_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})
_SILERO_ALIASES = frozenset({"silero", "silero_ru", "silero-ru", "ru"})
_SUPERTONIC_ALIASES = frozenset({"supertonic", "supertonic3", "supertonic-3", "onnx"})
_AUDIO_PIPELINES = frozenset({"native", "stt", "hybrid"})

# Optional extra RAG/document context injected into system prompt dynamically.
_extra_context_lock = threading.Lock()
_extra_context: str = ""


class ContextPayload(BaseModel):
    text: str


# ── small helpers ─────────────────────────────────────────────────────────
def audio_log(event: str, **kwargs: Any) -> None:
    if not config.AUDIO_DEBUG:
        return
    try:
        print("[VOICE] " + json.dumps({"event": event, **kwargs}, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(f"[VOICE] log failed: {exc}", flush=True)


def _clamp_f(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(v):
        return default
    return max(lo, min(hi, v))


def _clamp_i(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
    return default


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _pcm_float32_to_b64(pcm: np.ndarray) -> str:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    pcm_int16 = (arr * config.INT16_MAX).clip(config.INT16_MIN, config.INT16_MAX).astype(np.int16)
    return base64.b64encode(pcm_int16.tobytes()).decode("ascii")


def get_extra_context() -> str:
    with _extra_context_lock:
        return _extra_context


def set_extra_context(text: str) -> tuple[int, bool]:
    global _extra_context
    raw = text or ""
    limit = max(0, config.MAX_EXTRA_CONTEXT_CHARS)
    truncated = len(raw) > limit
    with _extra_context_lock:
        _extra_context = raw[:limit]
        return len(_extra_context), truncated


# ── text cleaning / TTS chunking ──────────────────────────────────────────
def sanitize_tts_text(text: str) -> str:
    cleaned = llama_client.strip_control_tags(text or "")
    cleaned = _EMOJI_RE.sub("", cleaned)
    for ch in ("*", "_", "`", "#"):
        cleaned = cleaned.replace(ch, "")
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def clean_generated_response(text: str) -> str:
    cleaned = llama_client.strip_control_tags(text or "")
    cleaned = _SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def extract_sentences(buffer: str) -> tuple[list[str], str]:
    complete: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(buffer):
        end = match.end()
        sentence = buffer[start:end].strip()
        if sentence:
            complete.append(sentence)
        start = end
    return complete, buffer[start:]


def extract_speak_chunks(
    buffer: str,
    *,
    force: bool = False,
    first: bool = False,
) -> tuple[list[str], str]:
    buf = _SPACE_RE.sub(" ", (buffer or "").strip())
    if not buf:
        return [], ""

    min_clean = max(1, config.TTS_MIN_CLEAN_CHUNK_CHARS)

    if config.TTS_SENTENCE_STREAMING:
        complete, tail = extract_sentences(buf)
        if complete:
            min_sentence = (
                config.TTS_FIRST_MIN_SENTENCE_CHARS if first else config.TTS_NEXT_MIN_SENTENCE_CHARS
            )
            out: list[str] = []
            carry = ""
            for sentence in complete:
                sentence = _SPACE_RE.sub(" ", sentence.strip())
                if not sentence:
                    continue
                if carry:
                    sentence = f"{carry} {sentence}".strip()
                    carry = ""
                if len(sentence) < min_sentence and not force:
                    carry = sentence
                    continue
                clean = sanitize_tts_text(sentence)
                if len(clean) >= min_clean:
                    out.append(clean)
            if out:
                rest_parts = []
                if carry:
                    rest_parts.append(carry)
                if tail.strip():
                    rest_parts.append(tail.strip())
                return out, " ".join(rest_parts).strip()
            if not tail.strip() and not carry:
                return [], ""

    first_chars = max(1, config.TTS_EARLY_CHARS)
    target_chars = max(first_chars, config.TTS_LONG_CHARS)
    max_chars = max(target_chars, config.TTS_MAX_CHARS)
    threshold = first_chars if first else target_chars
    min_sentence = (
        config.TTS_FIRST_MIN_SENTENCE_CHARS if first else config.TTS_NEXT_MIN_SENTENCE_CHARS
    )

    out_chunks: list[str] = []
    while len(buf) >= threshold:
        window_len = min(len(buf), max_chars)
        window = buf[:window_len]
        split_at = -1

        ends = [m.end() for m in _SENTENCE_END_RE.finditer(window) if m.end() >= min_sentence]
        if ends:
            split_at = ends[0]

        if split_at < 0 and config.TTS_SPLIT_ON_COMMA:
            for sep in _CLAUSE_SEPARATORS:
                idx = window.rfind(sep, threshold, window_len)
                if idx >= threshold:
                    split_at = idx + len(sep)
                    break

        if split_at < 0:
            idx = window.rfind(" ", threshold, window_len)
            if idx >= threshold:
                split_at = idx + 1

        if split_at < 0:
            break

        chunk = sanitize_tts_text(buf[:split_at])
        if len(chunk) >= min_clean:
            out_chunks.append(chunk)
        buf = buf[split_at:].lstrip()
        threshold = target_chars
        min_sentence = config.TTS_NEXT_MIN_SENTENCE_CHARS
        first = False

    if force and buf:
        chunk = sanitize_tts_text(buf)
        if len(chunk) >= min_clean:
            out_chunks.append(chunk)
        buf = ""

    return out_chunks, buf


# ── TTS backend cache (one model instance per engine+model_id) ────────────
_tts_backends: dict[str, Any] = {}
_tts_state_lock = threading.Lock()
_tts_load_locks: dict[str, threading.Lock] = {}
_tts_loading: set[str] = set()
_tts_errors: dict[str, str] = {}


def normalize_tts_engine(value: Any) -> str:
    raw = str(value if value is not None else config.TTS_ENGINE_DEFAULT).strip().lower()
    if not raw:
        raw = config.TTS_ENGINE_DEFAULT
    if raw in _SILERO_ALIASES:
        return "silero"
    if raw in _SUPERTONIC_ALIASES:
        return "supertonic"
    return "silero" if config.TTS_ENGINE_DEFAULT in _SILERO_ALIASES else "supertonic"


def extract_tts_params(source: dict[str, Any] | None, *, engine: str | None = None) -> dict[str, Any]:
    """Read per-request TTS overrides cleanly.

    Intentionally ignores top-level generic `lang` because the legacy frontend
    hardcodes `lang: "en"` on chat messages; reads `tts_lang` instead so
    Supertonic preserves Cyrillic/Latin auto-detection.
    """
    s = source or {}
    eng = normalize_tts_engine(engine if engine is not None else s.get("tts_engine"))
    raw_voice = s.get("voice")
    raw_speaker = s.get("silero_speaker") or s.get("speaker") or raw_voice
    raw_sup_voice = s.get("supertonic_voice") or raw_voice or s.get("speaker")

    if eng == "silero":
        speed = _opt_float(s.get("silero_speed"))
        if speed is None:
            speed = _opt_float(s.get("speed"))
    else:
        speed = _opt_float(s.get("supertonic_speed"))
        if speed is None:
            speed = _opt_float(s.get("tts_speed"))
        if speed is None:
            speed = _opt_float(s.get("speed"))

    tts_lang = s.get("tts_lang")
    lang_str = str(tts_lang).strip() if tts_lang is not None and str(tts_lang).strip() else None

    raw_sr = s.get("silero_sample_rate") if s.get("silero_sample_rate") is not None else s.get("sample_rate")
    raw_steps = s.get("tts_steps") if s.get("tts_steps") is not None else s.get("total_steps")

    return {
        "silero_model": str(s.get("silero_model") or config.SILERO_MODEL).strip() or config.SILERO_MODEL,
        "silero_speaker": str(raw_speaker).strip() if raw_speaker is not None and str(raw_speaker).strip() else None,
        "silero_sample_rate": _opt_int(raw_sr),
        "supertonic_model": str(s.get("supertonic_model") or config.SUPERTONIC_MODEL).strip() or config.SUPERTONIC_MODEL,
        "supertonic_voice": str(raw_sup_voice).strip() if raw_sup_voice is not None and str(raw_sup_voice).strip() else None,
        "speed": speed,
        "lang": lang_str,
        "total_steps": _opt_int(raw_steps),
    }


def tts_cache_key(engine: str, params: dict[str, Any] | None = None) -> str:
    eng = normalize_tts_engine(engine)
    p = params or {}
    if eng == "silero":
        model_id = str(p.get("silero_model") or config.SILERO_MODEL).strip() or config.SILERO_MODEL
        return f"silero:{model_id}"
    model_id = str(p.get("supertonic_model") or config.SUPERTONIC_MODEL).strip() or config.SUPERTONIC_MODEL
    return f"supertonic:{model_id}"


def _get_load_lock(key: str) -> threading.Lock:
    with _tts_state_lock:
        lock = _tts_load_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _tts_load_locks[key] = lock
        return lock


def get_tts_backend(engine: str, params: dict[str, Any] | None = None) -> Any:
    eng = normalize_tts_engine(engine)
    p = params or extract_tts_params({}, engine=eng)
    key = tts_cache_key(eng, p)

    with _tts_state_lock:
        existing = _tts_backends.get(key)
        if existing is not None:
            return existing

    load_lock = _get_load_lock(key)
    with load_lock:
        with _tts_state_lock:
            existing = _tts_backends.get(key)
            if existing is not None:
                return existing

        try:
            if eng == "silero":
                if _silero_mod is None:
                    raise RuntimeError(f"Silero backend unavailable: {TTS_SILERO_ERR}")
                backend = _silero_mod.load(
                    model_id=p.get("silero_model") or config.SILERO_MODEL,
                    speaker=p.get("silero_speaker") or config.SILERO_SPEAKER,
                    sample_rate=p.get("silero_sample_rate") or config.SILERO_SAMPLE_RATE,
                    speed=p.get("speed") if p.get("speed") is not None else config.SILERO_SPEED,
                )
            else:
                if _supertonic_mod is None:
                    raise RuntimeError(f"Supertonic backend unavailable: {TTS_SUPERTONIC_ERR}")
                backend = _supertonic_mod.load(
                    model_id=p.get("supertonic_model") or config.SUPERTONIC_MODEL,
                    lang=p.get("lang") or config.SUPERTONIC_LANG,
                    voice=p.get("supertonic_voice") or config.SUPERTONIC_VOICE,
                    speed=p.get("speed") if p.get("speed") is not None else config.SUPERTONIC_SPEED,
                    total_steps=p.get("total_steps") if p.get("total_steps") is not None else config.SUPERTONIC_STEPS,
                )
        except Exception as exc:
            with _tts_state_lock:
                _tts_errors[key] = f"{type(exc).__name__}: {exc}"
            raise

        with _tts_state_lock:
            _tts_backends[key] = backend
            _tts_errors.pop(key, None)
        return backend


def synthesize_tts_chunk(
    backend: Any,
    engine: str,
    text: str,
    params: dict[str, Any],
) -> tuple[np.ndarray, int]:
    eng = normalize_tts_engine(engine)
    if eng == "silero":
        return backend.synthesize(
            text,
            speaker=params.get("silero_speaker"),
            speed=params.get("speed"),
            sample_rate=params.get("silero_sample_rate"),
        )
    return backend.synthesize(
        text,
        voice=params.get("supertonic_voice"),
        speed=params.get("speed"),
        lang=params.get("lang"),
        total_steps=params.get("total_steps"),
    )


def start_tts_background_load(engine: str, params: dict[str, Any] | None = None) -> None:
    if not config.TTS_BACKGROUND_PRELOAD:
        return
    p = params or extract_tts_params({}, engine=engine)
    key = tts_cache_key(engine, p)
    with _tts_state_lock:
        if key in _tts_backends or key in _tts_loading:
            return
        _tts_loading.add(key)

    def _load() -> None:
        try:
            print(f"🔊 Background TTS load started: {key}")
            get_tts_backend(engine, p)
            print(f"✅ Background TTS ready: {key}")
        except Exception as exc:
            print(f"⚠️ Background TTS load failed ({key}): {exc}")
        finally:
            with _tts_state_lock:
                _tts_loading.discard(key)

    threading.Thread(target=_load, daemon=True, name=f"tts-preload-{key}").start()


def tts_status() -> dict[str, Any]:
    with _tts_state_lock:
        loaded = {k: v.info() for k, v in _tts_backends.items() if hasattr(v, "info")}
        loaded_keys = sorted(_tts_backends.keys())
        loading = sorted(_tts_loading)
        errors = dict(_tts_errors)

    silero_models = _silero_mod.list_local_models() if _silero_mod is not None else []
    supertonic_voices = _supertonic_mod.list_local_voices() if _supertonic_mod is not None else []
    return {
        "default_engine": normalize_tts_engine(config.TTS_ENGINE_DEFAULT),
        "loaded_keys": loaded_keys,
        "loading": loading,
        "errors": errors,
        "loaded_info": loaded,
        "silero_available": _silero_mod is not None,
        "silero_import_error": str(TTS_SILERO_ERR) if TTS_SILERO_ERR else None,
        "silero_local_models": silero_models,
        "silero_speakers": list(config.SILERO_ALLOWED_SPEAKERS),
        "silero_sample_rates": list(config.SILERO_ALLOWED_SAMPLE_RATES),
        "supertonic_available": _supertonic_mod is not None,
        "supertonic_import_error": str(TTS_SUPERTONIC_ERR) if TTS_SUPERTONIC_ERR else None,
        "supertonic_local_voices": supertonic_voices,
    }


# ── sampler / reasoning / sessions / messages ─────────────────────────────
def normalize_sampler(settings: dict[str, Any] | None) -> dict[str, Any]:
    s = settings or {}
    d = config.DEFAULT_SAMPLER
    max_out = _clamp_i(
        s.get("max_output_tokens", config.MAX_OUTPUT_TOKENS_DEFAULT),
        config.MAX_OUTPUT_TOKENS_DEFAULT,
        -1,
        config.MAX_OUTPUT_TOKENS_MAX,
    )
    if max_out > 0:
        max_out = max(config.MAX_OUTPUT_TOKENS_MIN, min(config.MAX_OUTPUT_TOKENS_MAX, max_out))

    return {
        "temperature": _clamp_f(s.get("temperature"), float(d["temperature"]), config.TEMPERATURE_MIN, config.TEMPERATURE_MAX),
        "top_p": _clamp_f(s.get("top_p"), float(d["top_p"]), config.PROB_MIN, config.PROB_MAX),
        "top_k": _clamp_i(s.get("top_k"), int(d["top_k"]), config.TOP_K_MIN, config.TOP_K_MAX),
        "min_p": _clamp_f(s.get("min_p"), float(d["min_p"]), config.PROB_MIN, config.PROB_MAX),
        "typical_p": _clamp_f(s.get("typical_p"), float(d["typical_p"]), config.PROB_MIN, config.PROB_MAX),
        "repeat_penalty": _clamp_f(s.get("repeat_penalty"), float(d["repeat_penalty"]), config.REPEAT_PENALTY_MIN, config.REPEAT_PENALTY_MAX),
        "repeat_last_n": _clamp_i(s.get("repeat_last_n"), int(d["repeat_last_n"]), config.REPEAT_LAST_N_MIN, config.REPEAT_LAST_N_MAX),
        "seed": _clamp_i(s.get("seed"), int(d["seed"]), config.SEED_MIN, config.SEED_MAX),
        "xtc_probability": _clamp_f(s.get("xtc_probability"), float(d["xtc_probability"]), config.PROB_MIN, config.PROB_MAX),
        "xtc_order": _clamp_i(s.get("xtc_order"), int(d["xtc_order"]), 0, 100),
        "top_n_sigma": _clamp_f(s.get("top_n_sigma"), float(d["top_n_sigma"]), 0.0, 10.0),
        "mirostat": _clamp_i(s.get("mirostat"), int(d["mirostat"]), 0, 2),
        "mirostat_tau": _clamp_f(s.get("mirostat_tau"), float(d["mirostat_tau"]), 0.1, 20.0),
        "mirostat_eta": _clamp_f(s.get("mirostat_eta"), float(d["mirostat_eta"]), 0.001, 1.0),
        "max_output_tokens": max_out,
    }


def resolve_enable_thinking(settings: dict[str, Any], msg: dict[str, Any]) -> bool:
    if "enable_thinking" in settings and settings["enable_thinking"] is not None:
        return _parse_bool(settings["enable_thinking"], config.REASONING_DEFAULT_ENABLED)
    if "enable_thinking" in msg and msg["enable_thinking"] is not None:
        return _parse_bool(msg["enable_thinking"], config.REASONING_DEFAULT_ENABLED)
    return config.REASONING_DEFAULT_ENABLED


def resolve_reasoning_effort(settings: dict[str, Any], msg: dict[str, Any]) -> str | None:
    raw = settings.get("reasoning_effort")
    if raw is None or not str(raw).strip():
        raw = msg.get("reasoning_effort")
    if raw is None:
        return None
    val = str(raw).strip().lower()
    return val or None


@dataclass
class LlamaSession:
    chat_id: str
    prompt_id: str
    system_prompt: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)


def stable_prompt_id(prompt: str) -> str:
    digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
    return digest[: max(4, config.PROMPT_HASH_HEX_LEN)]


def context_headroom_for(n_ctx: int) -> int:
    effective_ctx = n_ctx if n_ctx > 0 else config.LLAMA_CTX_SIZE
    div = max(1, config.CONTEXT_HEADROOM_DIVISOR)
    return max(
        config.CONTEXT_HEADROOM_MIN,
        min(config.CONTEXT_HEADROOM_MAX, effective_ctx // div),
    )


def rotate_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(history) <= config.HISTORY_MIN_ROTATE_LEN:
        return history
    den = max(1, config.HISTORY_ROTATE_KEEP_DEN)
    num = max(1, min(den - 1, config.HISTORY_ROTATE_KEEP_NUM))
    keep = 1 + max(2, (len(history) - 1) * num // den)
    while keep > 3 and history[-(keep - 1)].get("role") != "user":
        keep -= 1
    if keep >= len(history):
        keep = max(2, len(history) - 2)
    return [history[0]] + history[-(keep - 1) :]


def llama_system_prompt(system_prompt: str) -> str:
    base = system_prompt.strip() or config.DEFAULT_SYSTEM_PROMPT
    extra = get_extra_context()
    if extra:
        base += f"\n\n[DOCUMENT CONTEXT (RAG)]:\n{extra}"
    return base


def normalize_client_history(msg: dict[str, Any]) -> list[dict[str, str]]:
    raw = msg.get("history")
    if not isinstance(raw, list) or config.LLAMA_HISTORY_TURNS <= 0:
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = str(item.get("text") or item.get("content") or "").strip()
        if not text or text.startswith("[ERROR]"):
            continue
        out.append({"role": role, "content": _SPACE_RE.sub(" ", text)[: config.MAX_HISTORY_MSG_CHARS]})
    return out[-max(2, config.LLAMA_HISTORY_TURNS * 2) :]


def extract_image_infos(msg: dict[str, Any], limit: int | None = None) -> list[dict[str, str]]:
    max_imgs = max(1, config.LLAMA_MAX_IMAGES if limit is None else limit)
    infos: list[dict[str, str]] = []

    def add_item(item: Any, default_source: str = "image") -> None:
        if len(infos) >= max_imgs:
            return
        source = default_source
        blob: Any = None
        if isinstance(item, dict):
            blob = item.get("blob") or item.get("image") or item.get("data")
            raw_src = str(item.get("source") or item.get("name") or source).strip().lower()
            source = raw_src[: config.MAX_IMAGE_SOURCE_LEN] or source
        else:
            blob = item
        if isinstance(blob, str) and blob.strip():
            infos.append({"source": source, "blob": blob.strip()})

    direct = msg.get("image")
    if isinstance(direct, str) and direct.strip():
        add_item({"source": "image", "blob": direct.strip()})
    for item in msg.get("images") or []:
        add_item(item, "image")
    for item in msg.get("frames") or []:
        add_item(item, "frame")
    return infos[:max_imgs]


def data_uri(b64: str) -> str:
    clean = (b64 or "").strip()
    if clean.startswith("data:"):
        return clean
    if clean.startswith("iVBORw0KGgo"):
        mime = "image/png"
    elif clean.startswith("UklGR"):
        mime = "image/webp"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64,{clean}"


def build_user_content(
    user_text: str,
    image_infos: list[dict[str, str]],
    audio_b64s: list[str],
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for info in image_infos:
        blob = info.get("blob")
        if blob:
            parts.append({"type": "image_url", "image_url": {"url": data_uri(blob)}})
    for b64 in audio_b64s:
        if stt.valid_audio_b64(b64):
            parts.append({"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})

    if user_text:
        prompt_text = user_text.strip()
    elif audio_b64s:
        prompt_text = config.DEFAULT_AUDIO_PROMPT
    elif image_infos:
        prompt_text = config.DEFAULT_IMAGE_PROMPT
    else:
        prompt_text = config.DEFAULT_CONTINUE_PROMPT
    parts.append({"type": "text", "text": prompt_text})
    return parts


def build_llama_messages(
    system_prompt: str,
    history: list[dict[str, Any]],
    user_text: str,
    image_infos: list[dict[str, str]],
    audio_b64s: list[str],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": llama_system_prompt(system_prompt)}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": build_user_content(user_text, image_infos, audio_b64s)})
    return messages


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    divisor = max(1, config.TOKENS_PER_CHAR_DIVISOR)
    overhead = config.MESSAGE_TOKEN_OVERHEAD
    bytes_per_sec = max(1, config.AUDIO_BYTES_PER_SECOND)
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            total += len(content) // divisor + overhead
            continue
        if isinstance(content, list):
            for part in content:
                ptype = part.get("type") if isinstance(part, dict) else None
                if ptype == "text":
                    total += len(part.get("text", "")) // divisor
                elif ptype == "input_audio":
                    data_len = len(part.get("input_audio", {}).get("data", ""))
                    raw_bytes = (data_len * 3) // 4
                    total += (raw_bytes // bytes_per_sec) * config.AUDIO_TOKENS_PER_SECOND
                else:
                    total += config.IMAGE_TOKEN_ESTIMATE
        total += overhead
    return total


def build_status_payload(caps: llama_client.ModelCapabilities) -> dict[str, Any]:
    return {
        **config.public_defaults(),
        "backend": caps.backend or config.LLM_BACKEND,
        "model_label": caps.model_label or llama_client.model_label(),
        "model": caps.model_id or config.LLAMA_MODEL,
        "launcher_name": config.LAUNCHER_NAME,
        "ctx_size": caps.n_ctx or config.LLAMA_CTX_SIZE,
        "supports_native_audio": caps.supports_audio,
        "supports_vision": caps.supports_vision,
        "supports_video": caps.supports_video,
        "supports_thinking": caps.supports_thinking,
        "reasoning_effort_levels": caps.reasoning_effort_levels,
        "capabilities_source": caps.source,
        "build_info": caps.build_info,
        "llm_voices": caps.voices,
        "stt": stt.status(),
        "tts": tts_status(),
        "extra_context_chars": len(get_extra_context()),
        "talking_head_enabled": config.TALKING_HEAD_ENABLED,
    }


def build_ws_app_status(caps: llama_client.ModelCapabilities) -> dict[str, Any]:
    return {
        "type": "app_status",
        "backend": caps.backend or config.LLM_BACKEND,
        "model_label": caps.model_label or llama_client.model_label(),
        "model": caps.model_id or config.LLAMA_MODEL,
        "launcher_name": config.LAUNCHER_NAME,
        "offline_mode": config.OFFLINE_MODE,
        "n_ctx": caps.n_ctx or config.LLAMA_CTX_SIZE,
        "supports_native_audio": caps.supports_audio,
        "supports_vision": caps.supports_vision,
        "supports_thinking": caps.supports_thinking,
        "reasoning_effort_levels": caps.reasoning_effort_levels,
        "tts_engine": normalize_tts_engine(config.TTS_ENGINE_DEFAULT),
        "stt_engine": stt.normalize_engine(),
    }


async def send_to_talking_head(text: str, audio_b64: str, sample_rate: int) -> None:
    try:
        import websockets

        async with websockets.connect(
            config.TALKING_HEAD_WS,
            open_timeout=config.TALKING_HEAD_OPEN_TIMEOUT_S,
            close_timeout=config.TALKING_HEAD_CLOSE_TIMEOUT_S,
        ) as ws_th:
            await ws_th.send(
                json.dumps(
                    {"action": "speak", "text": text, "audio": audio_b64, "sample_rate": sample_rate},
                    ensure_ascii=False,
                )
            )
    except Exception:
        pass


# ── app lifecycle & HTTP routes ───────────────────────────────────────────
def load_models() -> None:
    print(f"🧠 LLM backend: {config.LLM_BACKEND} | offline={config.OFFLINE_MODE}")
    caps = llama_client.start()
    print(
        f"🧩 Capabilities: vision={caps.supports_vision} audio={caps.supports_audio} "
        f"thinking={caps.supports_thinking} n_ctx={caps.n_ctx} source={caps.source}"
    )
    tts_engine = normalize_tts_engine(config.TTS_ENGINE_DEFAULT)
    start_tts_background_load(tts_engine, extract_tts_params({}, engine=tts_engine))
    stt.preload()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(load_models)
    try:
        yield
    finally:
        await asyncio.to_thread(llama_client.stop)


app = FastAPI(lifespan=lifespan)

if config.STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


@app.get("/")
async def root() -> HTMLResponse:
    index_path = config.PROJECT_ROOT / "index.html"
    if not index_path.is_file():
        return HTMLResponse(content="<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "backend": config.LLM_BACKEND}


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    caps = llama_client.get_capabilities()
    return build_status_payload(caps)


@app.get("/api/capabilities")
async def api_capabilities(refresh: bool = False) -> dict[str, Any]:
    caps = await asyncio.to_thread(llama_client.probe_capabilities, refresh)
    return caps.to_dict()


@app.get("/api/tts/voices")
async def api_tts_voices() -> dict[str, Any]:
    return tts_status()


@app.post("/api/upload_context")
async def upload_context(payload: ContextPayload) -> dict[str, Any]:
    chars, truncated = set_extra_context(payload.text)
    return {"ok": True, "chars": chars, "truncated": truncated}


@app.post("/api/clear_context")
async def clear_context() -> dict[str, Any]:
    set_extra_context("")
    return {"ok": True}


# ── WebSocket endpoint ────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    send_lock = asyncio.Lock()
    ws_closed = False

    async def send_json(payload: dict[str, Any]) -> bool:
        nonlocal ws_closed
        if ws_closed:
            return False
        text = json.dumps(payload, ensure_ascii=False)
        async with send_lock:
            if ws_closed:
                return False
            try:
                await ws.send_text(text)
                return True
            except Exception:
                ws_closed = True
                return False

    caps = llama_client.get_capabilities()
    await send_json(build_ws_app_status(caps))

    interrupted = asyncio.Event()
    cancelled_order: deque[str] = deque(maxlen=_CANCELLED_HISTORY_MAX)
    cancelled_set: set[str] = set()
    msg_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    sessions: dict[str, LlamaSession] = {}
    active: dict[str, Any] = {"stream": None, "request_id": None}
    bg_tasks: set[asyncio.Task[Any]] = set()
    frame_image: str | None = None
    speech_chunks: list[str] = []
    priming = {"active": False}
    loop = asyncio.get_running_loop()

    def track_task(coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return task

    def mark_cancelled(rid: str) -> None:
        if not rid or rid in cancelled_set:
            return
        if len(cancelled_order) == cancelled_order.maxlen:
            oldest = cancelled_order.popleft()
            cancelled_set.discard(oldest)
        cancelled_order.append(rid)
        cancelled_set.add(rid)

    def request_cancelled(request_id: str) -> bool:
        return bool(request_id and request_id in cancelled_set) or interrupted.is_set()

    def get_session(chat_id: str, system_prompt: str) -> LlamaSession:
        prompt_id = stable_prompt_id(system_prompt)
        existing = sessions.get(chat_id)
        if existing and existing.prompt_id == prompt_id:
            return existing
        if len(sessions) >= max(1, config.MAX_SESSIONS):
            sessions.pop(next(iter(sessions)))
        session = LlamaSession(chat_id=chat_id, prompt_id=prompt_id, system_prompt=system_prompt)
        sessions[chat_id] = session
        return session

    def prime(chat_id: str, image_b64: str | None, audio_b64s: list[str]) -> None:
        if not config.LLAMA_ENABLE_CACHE_PRIME or priming["active"]:
            return
        live_caps = llama_client.get_capabilities()
        img_infos = (
            [{"source": "frame", "blob": image_b64}]
            if (image_b64 and live_caps.supports_vision)
            else []
        )
        aud_list = audio_b64s if live_caps.supports_audio else []
        if not img_infos and not aud_list:
            return
        priming["active"] = True

        async def _run_prime() -> None:
            try:
                sess = sessions.get(chat_id) or next(iter(sessions.values()), None)
                sys_prompt = sess.system_prompt if sess else config.DEFAULT_SYSTEM_PROMPT
                hist = list(sess.history) if sess else []
                msgs = build_llama_messages(sys_prompt, hist, "", img_infos, aud_list)
                await asyncio.to_thread(llama_client.prime_cache, msgs)
            except Exception as exc:
                print(f"⚡ cache priming failed (non-fatal): {exc}")
            finally:
                priming["active"] = False

        track_task(_run_prime())

    async def receiver() -> None:
        nonlocal frame_image, speech_chunks, ws_closed
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                chat_id = str(msg.get("chat_id") or "default")[: config.MAX_CHAT_ID_LEN]

                if mtype == "ping":
                    pong: dict[str, Any] = {"type": "pong"}
                    if "t" in msg:
                        pong["t"] = msg["t"]
                    await send_json(pong)
                elif mtype == "interrupt":
                    rid = str(msg.get("request_id") or "").strip()
                    if rid:
                        mark_cancelled(rid)
                    cur_rid = active.get("request_id")
                    if not rid or rid == cur_rid:
                        interrupted.set()
                        stream = active.get("stream")
                        if stream is not None:
                            stream.cancel()
                elif mtype == "ready":
                    if active.get("request_id") is None:
                        interrupted.clear()
                elif mtype == "reset":
                    sessions.pop(chat_id, None)
                    frame_image = None
                    speech_chunks = []
                elif mtype == "frame":
                    live_caps = llama_client.get_capabilities()
                    if msg.get("image") and live_caps.supports_vision:
                        frame_image = str(msg["image"]).strip()
                        speech_chunks = []
                        prime(chat_id, frame_image, [])
                elif mtype == "speech_chunk":
                    if msg.get("seq") == 0:
                        speech_chunks = []
                    aud = msg.get("audio")
                    if stt.valid_audio_b64(aud):
                        speech_chunks.append(str(aud))
                        prime(chat_id, frame_image, list(speech_chunks))
                else:
                    await msg_queue.put(msg)
        except WebSocketDisconnect:
            ws_closed = True
            await msg_queue.put(None)
        except Exception as exc:
            print(f"WebSocket receiver error: {exc}")
            ws_closed = True
            await msg_queue.put(None)

    async def handle_tts_replay(msg: dict[str, Any]) -> None:
        tts_rid = str(msg.get("request_id") or f"tts-{int(time.time() * 1000)}")
        if request_cancelled(tts_rid):
            return
        tts_text = sanitize_tts_text(str(msg.get("text") or ""))
        if not tts_text:
            return
        engine_name = normalize_tts_engine(msg.get("tts_engine"))
        tts_params = extract_tts_params(msg, engine=engine_name)
        active["request_id"] = tts_rid
        t0 = time.monotonic()
        audio_started = False
        try:
            backend = await asyncio.to_thread(get_tts_backend, engine_name, tts_params)
            sentences = extract_speak_chunks(tts_text, force=True, first=True)[0]
            sent_idx = 0
            for sentence in sentences:
                if request_cancelled(tts_rid) or ws_closed:
                    break
                pcm, actual_sr = await asyncio.to_thread(
                    synthesize_tts_chunk, backend, engine_name, sentence, tts_params
                )
                if request_cancelled(tts_rid) or ws_closed:
                    break
                if pcm.size == 0:
                    continue
                if not audio_started:
                    await send_json(
                        {"type": "audio_start", "request_id": tts_rid, "sample_rate": actual_sr}
                    )
                    audio_started = True
                await send_json(
                    {
                        "type": "audio_chunk",
                        "request_id": tts_rid,
                        "audio": _pcm_float32_to_b64(pcm),
                        "index": sent_idx,
                    }
                )
                sent_idx += 1
            if audio_started and not request_cancelled(tts_rid):
                await send_json(
                    {
                        "type": "audio_end",
                        "request_id": tts_rid,
                        "tts_time": round(time.monotonic() - t0, 2),
                    }
                )
        except Exception as exc:
            print(f"[TTS replay] error: {exc}")
            if not request_cancelled(tts_rid):
                await send_json({"type": "error", "request_id": tts_rid, "message": f"TTS error: {exc}"})
        finally:
            if active.get("request_id") == tts_rid:
                active["request_id"] = None

    recv_task = asyncio.create_task(receiver())
    try:
        while True:
            msg = await msg_queue.get()
            if msg is None:
                break
            interrupted.clear()

            if msg.get("type") == "tts":
                await handle_tts_replay(msg)
                continue

            # ── normal turn ──
            request_id = str(msg.get("request_id") or f"r-{int(time.time() * 1000)}")
            if request_cancelled(request_id):
                continue

            chat_id = str(msg.get("chat_id") or "default")[: config.MAX_CHAT_ID_LEN]
            system_prompt = str(msg.get("system_prompt") or config.DEFAULT_SYSTEM_PROMPT)
            settings = msg.get("settings") if isinstance(msg.get("settings"), dict) else {}
            sampler = normalize_sampler(settings)
            enable_thinking = resolve_enable_thinking(settings, msg)
            reasoning_effort = resolve_reasoning_effort(settings, msg)

            server_tts_enabled = (
                str(settings.get("tts_mode") or "server").strip().lower() == "server"
            )
            tts_engine = normalize_tts_engine(settings.get("tts_engine"))
            tts_params = extract_tts_params(settings, engine=tts_engine)
            stt_model_choice = str(settings.get("stt_model") or config.STT_MODEL).strip() or config.STT_MODEL
            stt_engine_choice = str(settings.get("stt_engine") or config.STT_ENGINE).strip() or config.STT_ENGINE
            user_text = str(msg.get("text") or "").strip()

            live_caps = llama_client.get_capabilities()

            audio_b64s = list(speech_chunks)
            speech_chunks = []
            if stt.valid_audio_b64(msg.get("audio")):
                audio_b64s.append(str(msg["audio"]))

            pending_frame = frame_image
            frame_image = None
            image_infos: list[dict[str, str]] = []
            if live_caps.supports_vision:
                image_infos = extract_image_infos(msg, limit=config.LLAMA_MAX_IMAGES)
                if not image_infos and pending_frame:
                    image_infos = [{"source": "frame", "blob": pending_frame}]

            if not user_text and not audio_b64s and not image_infos:
                continue

            session = get_session(chat_id, system_prompt)
            active["request_id"] = request_id
            t0 = time.monotonic()

            # Audio pipeline: native / stt / hybrid; force STT if backend lacks native audio.
            audio_pipeline = (
                str(settings.get("audio_pipeline") or msg.get("audio_mode") or "native")
                .strip()
                .lower()
            )
            if audio_pipeline not in _AUDIO_PIPELINES:
                audio_pipeline = "native"
            if not live_caps.supports_audio and audio_pipeline in {"native", "hybrid"}:
                audio_pipeline = "stt"

            use_native_audio = live_caps.supports_audio and audio_pipeline in {"native", "hybrid"}
            need_text_for_llm = bool(audio_b64s) and not use_native_audio

            if audio_b64s:
                try:
                    audio_b64s[-1] = stt.pad_tail_silence_b64(audio_b64s[-1])
                except Exception:
                    pass

            llm_audio = audio_b64s if use_native_audio else []
            transcript = ""
            if audio_b64s and need_text_for_llm:
                stt_t0 = time.monotonic()
                audio_arr = await asyncio.to_thread(stt.decode_wav_b64_list, audio_b64s)
                transcript = await asyncio.to_thread(
                    stt.transcribe,
                    audio_arr,
                    stt_model_choice,
                    engine=stt_engine_choice,
                )
                audio_log(
                    "stt_done",
                    request_id=request_id,
                    chars=len(transcript),
                    ms=round((time.monotonic() - stt_t0) * 1000, 1),
                    model=stt_model_choice,
                )
                await send_json(
                    {
                        "type": "transcription",
                        "request_id": request_id,
                        "text": transcript,
                        "error": "" if transcript else "stt_empty",
                    }
                )
                if transcript:
                    user_text = user_text or transcript
                else:
                    audio_b64s = []
                    llm_audio = []
                    if not user_text and not image_infos:
                        await send_json(
                            {
                                "type": "error",
                                "request_id": request_id,
                                "message": "Не удалось распознать речь (проверьте локальную STT-модель).",
                            }
                        )
                        if active.get("request_id") == request_id:
                            active["request_id"] = None
                        continue

            # History + context budget rotation (works for BOTH client and server history).
            client_history = normalize_client_history(msg)
            using_client_history = bool(client_history)
            if using_client_history:
                history: list[dict[str, Any]] = client_history
            elif config.LLAMA_HISTORY_TURNS > 0:
                history = list(session.history[-config.LLAMA_HISTORY_TURNS * 2 :])
            else:
                history = []

            messages = build_llama_messages(session.system_prompt, history, user_text, image_infos, llm_audio)
            ctx_limit = live_caps.n_ctx or config.LLAMA_CTX_SIZE
            headroom = context_headroom_for(ctx_limit)
            budget = max(headroom, ctx_limit - 2 * headroom)
            est = estimate_tokens(messages)
            while est > budget and len(history) > config.HISTORY_MIN_ROTATE_LEN:
                rotated = rotate_history(history)
                if len(rotated) >= len(history):
                    break
                print(
                    f"Context near limit (est {est}/{ctx_limit}) — dropping "
                    f"{len(history) - len(rotated)} oldest messages"
                )
                history = rotated
                if not using_client_history:
                    session.history = list(rotated)
                messages = build_llama_messages(
                    session.system_prompt, history, user_text, image_infos, llm_audio
                )
                est = estimate_tokens(messages)

            audio_log(
                "turn_start",
                request_id=request_id,
                pipeline=audio_pipeline,
                thinking=enable_thinking,
                images=len(image_infos),
                audio_clips=len(llm_audio),
                est_tokens=est,
            )

            # Prepare TTS worker concurrently with LLM streaming.
            audio_started = False
            sentence_index = 0
            tts_total_time = 0.0
            tts_first_chunk_ms: float | None = None
            tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

            async def tts_worker() -> None:
                nonlocal audio_started, sentence_index, tts_total_time, tts_first_chunk_ms
                request_backend = None
                while True:
                    sentence = await tts_queue.get()
                    if sentence is None or request_cancelled(request_id) or ws_closed:
                        break
                    clean_sentence = sanitize_tts_text(sentence)
                    if len(clean_sentence) < max(1, config.TTS_MIN_CLEAN_CHUNK_CHARS):
                        continue
                    if request_backend is None:
                        try:
                            request_backend = await asyncio.to_thread(
                                get_tts_backend, tts_engine, tts_params
                            )
                        except Exception as exc:
                            print(f"[TTS] backend unavailable ({tts_engine}): {exc}")
                            break
                    tts0 = time.monotonic()
                    try:
                        pcm, actual_sr = await asyncio.to_thread(
                            synthesize_tts_chunk, request_backend, tts_engine, clean_sentence, tts_params
                        )
                    except Exception as exc:
                        print(f"[TTS] synthesis error ({tts_engine}): {exc}")
                        continue
                    tts_total_time += time.monotonic() - tts0
                    if request_cancelled(request_id) or ws_closed or pcm.size == 0:
                        continue
                    if not audio_started:
                        await send_json(
                            {"type": "audio_start", "request_id": request_id, "sample_rate": actual_sr}
                        )
                        audio_started = True
                        tts_first_chunk_ms = round((time.monotonic() - t0) * 1000, 1)
                        audio_log("tts_first_chunk", request_id=request_id, ms=tts_first_chunk_ms)
                    audio_b64 = _pcm_float32_to_b64(pcm)
                    await send_json(
                        {
                            "type": "audio_chunk",
                            "request_id": request_id,
                            "audio": audio_b64,
                            "index": sentence_index,
                        }
                    )
                    sentence_index += 1
                    if config.TALKING_HEAD_ENABLED:
                        track_task(send_to_talking_head(clean_sentence, audio_b64, actual_sr))

            tts_task = asyncio.create_task(tts_worker()) if (server_tts_enabled and config.TTS_STREAMING) else None

            # Parallel background STT for UI transcript display during native/hybrid turns.
            if audio_b64s and not need_text_for_llm:
                async def _bg_transcribe(
                    clips: list[str] = list(audio_b64s),
                    rid: str = request_id,
                    model_choice: str = stt_model_choice,
                    engine_choice: str = stt_engine_choice,
                ) -> None:
                    try:
                        audio_arr = await asyncio.to_thread(stt.decode_wav_b64_list, clips)
                        txt = await asyncio.to_thread(
                            stt.transcribe,
                            audio_arr,
                            model_choice,
                            engine=engine_choice,
                        )
                        if not request_cancelled(rid) and not ws_closed:
                            await send_json(
                                {
                                    "type": "transcription",
                                    "request_id": rid,
                                    "text": txt,
                                    "error": "" if txt else "stt_empty",
                                }
                            )
                    except Exception as exc:
                        audio_log("whisper_worker_failed", request_id=rid, err=str(exc))

                track_task(_bg_transcribe())

            visible_parts: list[str] = []
            sentence_buffer = ""
            first_tts_chunk = True
            llm_first_token_ms: float | None = None
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            finish_reason: str | None = None
            stream: llama_client.ChatStream | None = None

            async def enqueue_tts_chunk(chunk: str) -> None:
                nonlocal first_tts_chunk
                clean_chunk = sanitize_tts_text(chunk)
                if len(clean_chunk) < max(1, config.TTS_MIN_CLEAN_CHUNK_CHARS):
                    return
                first_tts_chunk = False
                if tts_task is not None:
                    await tts_queue.put(clean_chunk)

            try:
                if config.LLAMA_STREAMING:
                    llm_queue: asyncio.Queue[Any] = asyncio.Queue()
                    body = llama_client.build_chat_body(
                        messages,
                        stream=True,
                        sampler=sampler,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                    )
                    stream = llama_client.ChatStream(body)
                    active["stream"] = stream
                    if request_cancelled(request_id):
                        stream.cancel()
                    else:
                        def _safe_put(item: Any) -> None:
                            if not loop.is_closed():
                                try:
                                    loop.call_soon_threadsafe(llm_queue.put_nowait, item)
                                except RuntimeError:
                                    pass

                        def _stream_worker(s: llama_client.ChatStream = stream) -> None:
                            try:
                                s.run(
                                    on_delta=lambda txt: _safe_put(("__delta__", txt)),
                                    on_reasoning=lambda txt: _safe_put(("__think__", txt)),
                                )
                            except Exception as exc:
                                if not s.cancelled:
                                    _safe_put(("__error__", str(exc)))
                            finally:
                                if active.get("stream") is s:
                                    active["stream"] = None
                                _safe_put(
                                    (
                                        "__meta__",
                                        s.prompt_tokens,
                                        s.completion_tokens,
                                        s.finish_reason,
                                    )
                                )
                                _safe_put(None)

                        threading.Thread(
                            target=_stream_worker, daemon=True, name=f"llm-{request_id}"
                        ).start()

                        while True:
                            if request_cancelled(request_id) or ws_closed:
                                stream.cancel()
                                break
                            item = await llm_queue.get()
                            if item is None:
                                break
                            kind = item[0]
                            if kind == "__meta__":
                                prompt_tokens, completion_tokens, finish_reason = item[1], item[2], item[3]
                                continue
                            if kind == "__think__":
                                await send_json(
                                    {"type": "thinking_delta", "request_id": request_id, "text": item[1]}
                                )
                                continue
                            if kind == "__error__":
                                await send_json(
                                    {"type": "error", "request_id": request_id, "message": item[1]}
                                )
                                continue
                            delta = str(item[1])
                            if not delta:
                                continue
                            if llm_first_token_ms is None:
                                llm_first_token_ms = round((time.monotonic() - t0) * 1000, 1)
                                audio_log("llm_first_token", request_id=request_id, ms=llm_first_token_ms)
                            visible_parts.append(delta)
                            if config.TEXT_STREAMING:
                                await send_json(
                                    {"type": "text_delta", "request_id": request_id, "text": delta}
                                )
                            if tts_task is not None:
                                sentence_buffer += delta
                                chunks, sentence_buffer = extract_speak_chunks(
                                    sentence_buffer, force=False, first=first_tts_chunk
                                )
                                for chunk in chunks:
                                    await enqueue_tts_chunk(chunk)
                else:
                    # Non-streaming LLM mode (config.LLAMA_STREAMING=False)
                    full_reply = await asyncio.to_thread(
                        llama_client.chat_blocking,
                        messages,
                        max_tokens=sampler["max_output_tokens"] if sampler["max_output_tokens"] > 0 else 0,
                        sampler=sampler,
                        enable_thinking=enable_thinking,
                    )
                    if full_reply and not request_cancelled(request_id):
                        visible_parts.append(full_reply)
                        if config.TEXT_STREAMING:
                            await send_json(
                                {"type": "text_delta", "request_id": request_id, "text": full_reply}
                            )
                        sentence_buffer = full_reply

                llm_time = time.monotonic() - t0
                final_clean = clean_generated_response("".join(visible_parts))

                if tts_task is not None and not request_cancelled(request_id):
                    tail_chunks, sentence_buffer = extract_speak_chunks(
                        sentence_buffer, force=True, first=first_tts_chunk
                    )
                    for chunk in tail_chunks:
                        await enqueue_tts_chunk(chunk)

                if not request_cancelled(request_id) and not ws_closed:
                    if final_clean:
                        session.history.append(
                            {
                                "role": "user",
                                "content": (user_text.strip() or "[voice/media]")[: config.MAX_HISTORY_USER_SAVE_CHARS],
                            }
                        )
                        session.history.append(
                            {
                                "role": "assistant",
                                "content": final_clean[: config.MAX_HISTORY_ASSISTANT_SAVE_CHARS],
                            }
                        )
                    await send_json(
                        {
                            "type": "text_final",
                            "request_id": request_id,
                            "text": final_clean,
                            "llm_time": round(llm_time, 2),
                            "tts_time": round(tts_total_time, 2),
                            "sampler": sampler,
                            "backend": config.LLM_BACKEND,
                            "transcription": transcript or None,
                            "enable_thinking": enable_thinking,
                            "finish_reason": finish_reason,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                    )
                else:
                    audio_log("cancelled", request_id=request_id)

                if tts_task is not None:
                    await tts_queue.put(None)
                    await tts_task
                    if not request_cancelled(request_id) and not ws_closed:
                        await send_json(
                            {
                                "type": "audio_end",
                                "request_id": request_id,
                                "tts_time": round(tts_total_time, 2),
                            }
                        )
                elif server_tts_enabled and not config.TTS_STREAMING and final_clean and not request_cancelled(request_id):
                    # Non-streaming TTS fallback when TTS_STREAMING=0
                    try:
                        backend = await asyncio.to_thread(get_tts_backend, tts_engine, tts_params)
                        tts0 = time.monotonic()
                        pcm, actual_sr = await asyncio.to_thread(
                            synthesize_tts_chunk, backend, tts_engine, sanitize_tts_text(final_clean), tts_params
                        )
                        tts_total_time = time.monotonic() - tts0
                        if pcm.size > 0 and not request_cancelled(request_id) and not ws_closed:
                            await send_json(
                                {"type": "audio_start", "request_id": request_id, "sample_rate": actual_sr}
                            )
                            await send_json(
                                {
                                    "type": "audio_chunk",
                                    "request_id": request_id,
                                    "audio": _pcm_float32_to_b64(pcm),
                                    "index": 0,
                                }
                            )
                            await send_json(
                                {
                                    "type": "audio_end",
                                    "request_id": request_id,
                                    "tts_time": round(tts_total_time, 2),
                                }
                            )
                    except Exception as exc:
                        print(f"[TTS] non-streaming synthesis failed: {exc}")

                audio_log(
                    "turn_done",
                    request_id=request_id,
                    llm_s=round(llm_time, 2),
                    tts_s=round(tts_total_time, 2),
                    first_tok_ms=llm_first_token_ms,
                    first_tts_ms=tts_first_chunk_ms,
                    chars=len(final_clean),
                    cancelled=request_cancelled(request_id),
                )
            finally:
                if stream is not None and active.get("stream") is stream:
                    stream.cancel()
                    active["stream"] = None
                if tts_task is not None and not tts_task.done():
                    await tts_queue.put(None)
                    try:
                        await tts_task
                    except Exception:
                        pass
                if active.get("request_id") == request_id:
                    active["request_id"] = None
    except Exception as exc:
        print(f"WebSocket session error: {exc}")
    finally:
        ws_closed = True
        stream = active.get("stream")
        if stream is not None:
            stream.cancel()
            active["stream"] = None
        recv_task.cancel()
        for task in list(bg_tasks):
            task.cancel()
        await asyncio.gather(recv_task, *bg_tasks, return_exceptions=True)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        ws=config.UVICORN_WS_IMPL,
        log_level=config.UVICORN_LOG_LEVEL,
    )
