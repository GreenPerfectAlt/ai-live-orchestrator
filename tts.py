"""
tts.py — strictly offline-first Supertonic TTS backend (ONNX, CPU).

Key improvements over the legacy version:
- Single source of truth: all defaults, paths, limits, chunk size, steps,
  and offline/auto-download flags come from config.py (zero hardcoded magic
  numbers or forced network timeouts when running offline).
- Strict offline mode by default (config.SUPERTONIC_AUTO_DOWNLOAD=False when
  config.OFFLINE_MODE=True): verifies local model directory before loading
  and raises a clear error if files are missing instead of touching the net.
- Dynamic per-call voice (or speaker alias), speed, lang, and total_steps in
  generate()/synthesize() with thread-safe voice-style caching so switching
  voices or speed never reloads the model.
- Proper handling of lang="auto"/"mixed"/"na" per chunk (fixes the bug where
  passing lang="auto" bypassed script detection).
- Shared interface with tts_silero.py (sample_rate, generate(), synthesize(),
  info(), available_voices) so server.py treats both backends identically.
- Speakable-text guard, markdown/control glyph stripping (preserving English
  contractions like don't / it's and trimming spaces before punctuation), and
  safe float32 peak renormalization (no NaN/Inf or hard-clipping buzz).
"""
from __future__ import annotations

import os
import random as _random
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

import config

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:…])")
_CONTROL_RE = re.compile(r"[#*_`<>|{}\[\]\"]+")
_HAS_SPEAKABLE_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TERMINAL_PUNCT = ".!?…,:;"

_AUTO_LANG_TOKENS = frozenset({"", "auto", "mixed", "na", "detect"})
_DEFAULT_FALLBACK_LANG = config.env_str("SUPERTONIC_FALLBACK_LANG", "na")
_LANG_RU = "ru"
_LANG_EN = "en"

# Cross-engine voice aliases (e.g. when switching from Silero without resetting UI voice).
_VOICE_ALIASES: dict[str, str] = {
    "xenia": "F4",
    "kseniya": "F3",
    "baya": "F2",
    "female": "F4",
    "aidar": "M1",
    "eugene": "M2",
    "male": "M1",
}

# Tunable bounds & runtime options (sourced from env with sane defaults).
_SPEED_MIN = config.env_float("SUPERTONIC_SPEED_MIN", 0.70)
_SPEED_MAX = config.env_float("SUPERTONIC_SPEED_MAX", 1.50)
_STEPS_MIN = config.env_int("SUPERTONIC_STEPS_MIN", 1)
_STEPS_MAX = config.env_int("SUPERTONIC_STEPS_MAX", 16)
_PEAK_RENORM_THRESHOLD = config.env_float(
    "SUPERTONIC_PEAK_RENORM_THRESHOLD",
    config.SILERO_PEAK_RENORM_THRESHOLD,
)
_WARMUP_TEXT = config.env_str("SUPERTONIC_WARMUP_TEXT", "Привет.")
_APPEND_TERMINAL_PUNCT = config.env_bool("SUPERTONIC_APPEND_PUNCT", True)
_MODEL_DIR_OVERRIDE = config.env_str("SUPERTONIC_MODEL_DIR", "")
_VOICE_STYLES_SUBDIR = config.env_str("SUPERTONIC_VOICE_STYLES_SUBDIR", "voice_styles")

# Optional network download tuning — applied ONLY when auto-download is explicitly allowed.
if config.SUPERTONIC_AUTO_DOWNLOAD:
    os.environ.setdefault("HF_HUB_DISABLE_XET", config.env_str("HF_HUB_DISABLE_XET", "1"))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", config.env_str("HF_HUB_ENABLE_HF_TRANSFER", "0"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", config.env_str("HF_HUB_DISABLE_SYMLINKS_WARNING", "1"))
    _dl_timeout = config.env_str("HF_HUB_DOWNLOAD_TIMEOUT", "")
    _etag_timeout = config.env_str("HF_HUB_ETAG_TIMEOUT", "")
    if _dl_timeout:
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", _dl_timeout)
    if _etag_timeout:
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", _etag_timeout)


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the local Supertonic model directory."""
    raw = str(model_dir).strip() if model_dir is not None else _MODEL_DIR_OVERRIDE
    if raw:
        p = Path(raw).expanduser()
        return p.resolve() if p.is_absolute() else (config.PROJECT_ROOT / p).resolve()
    return config.SUPERTONIC_CACHE_DIR.resolve()


def _select_lang_for_text(text: str, configured_lang: str | None) -> str:
    """Pick language code for a chunk; auto-detect Cyrillic/Latin when requested."""
    cfg = str(configured_lang if configured_lang is not None else config.SUPERTONIC_LANG).strip().lower()
    if cfg not in _AUTO_LANG_TOKENS:
        return cfg

    cyr = len(_CYRILLIC_RE.findall(text))
    lat = len(_LATIN_RE.findall(text))
    if cyr > 0 and lat > 0:
        return _DEFAULT_FALLBACK_LANG
    if lat > 0 and cyr == 0:
        return _LANG_EN
    if cyr > 0:
        return _LANG_RU
    return _DEFAULT_FALLBACK_LANG


def _clean_text(text: str) -> str:
    """Strip markup/control glyphs and return '' if nothing speakable remains."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("—", "-").replace("–", "-")
    cleaned = _SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()
    if not cleaned or not _HAS_SPEAKABLE_RE.search(cleaned):
        return ""
    if _APPEND_TERMINAL_PUNCT and cleaned[-1] not in _TERMINAL_PUNCT:
        cleaned += "."
    return cleaned


def _clamp_speed(speed: float | None, fallback: float | None = None) -> float:
    base = config.SUPERTONIC_SPEED if fallback is None else fallback
    try:
        val = float(base if speed is None else speed)
    except (TypeError, ValueError):
        val = float(base)
    if not np.isfinite(val):
        val = float(base)
    return float(max(_SPEED_MIN, min(_SPEED_MAX, val)))


def _clamp_steps(steps: int | None, fallback: int | None = None) -> int:
    base = config.SUPERTONIC_STEPS if fallback is None else fallback
    try:
        val = int(base if steps is None else steps)
    except (TypeError, ValueError):
        val = int(base)
    return max(_STEPS_MIN, min(_STEPS_MAX, val))


def _as_float32_mono(wav: Any) -> np.ndarray:
    """Coerce model output to contiguous 1-D float32 in [-1, 1] without clipping buzz."""
    arr = np.asarray(wav, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr)))
    if peak > _PEAK_RENORM_THRESHOLD:
        arr = arr / peak
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def list_local_voices(model_dir: Path | None = None) -> list[str]:
    """List local voice style names discovered under <model_dir>/<voice_styles_subdir>."""
    base = resolve_model_dir(model_dir)
    styles_dir = base / _VOICE_STYLES_SUBDIR
    if not styles_dir.is_dir():
        return []
    return sorted(p.stem for p in styles_dir.glob("*.json") if p.is_file())


class TTSBackend:
    """Shared abstract interface for orchestrator TTS backends."""

    sample_rate: int = config.SUPERTONIC_SAMPLE_RATE

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
        sample_rate: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def generate(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
        *,
        speaker: str | None = None,
        sample_rate: int | None = None,
        total_steps: int | None = None,
    ) -> np.ndarray:
        arr, _ = self.synthesize(
            text,
            voice=voice,
            speaker=speaker,
            speed=speed,
            lang=lang,
            sample_rate=sample_rate,
            total_steps=total_steps,
        )
        return arr

    def info(self) -> dict[str, Any]:
        return {"engine": "unknown", "sample_rate": self.sample_rate}


class SupertonicBackend(TTSBackend):
    """Thread-safe Supertonic TTS backend with runtime voice/speed/lang/steps switching."""

    def __init__(
        self,
        model_id: str | None = None,
        lang: str | None = None,
        voice: str | None = None,
        speed: float | None = None,
        total_steps: int | None = None,
        model_dir: str | Path | None = None,
    ) -> None:
        self.model_id = str(model_id or config.SUPERTONIC_MODEL).strip() or config.SUPERTONIC_MODEL
        self._lang = str(config.SUPERTONIC_LANG if lang is None else lang).strip() or config.SUPERTONIC_LANG
        self._voice_name = str(config.SUPERTONIC_VOICE if voice is None else voice).strip() or config.SUPERTONIC_VOICE
        self._speed = _clamp_speed(speed)
        self._total_steps = _clamp_steps(total_steps)
        self._max_chunk_length = max(1, int(config.SUPERTONIC_MAX_CHUNK_LENGTH))
        self._model_dir = resolve_model_dir(model_dir)
        self._lock = threading.Lock()
        self._voice_cache: dict[str, Any] = {}

        if not config.SUPERTONIC_AUTO_DOWNLOAD:
            if not self._model_dir.is_dir() or not any(self._model_dir.iterdir()):
                raise FileNotFoundError(
                    f"Supertonic model {self.model_id!r} not found locally (OFFLINE_MODE=1). "
                    f"Expected files in: {self._model_dir}. "
                    "Set SUPERTONIC_CACHE_DIR / SUPERTONIC_MODEL_DIR or enable SUPERTONIC_AUTO_DOWNLOAD=1."
                )
        else:
            self._model_dir.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("SUPERTONIC_CACHE_DIR", str(self._model_dir))

        try:
            from supertonic import TTS
        except Exception as exc:
            raise RuntimeError(
                "Supertonic package is not installed in the active Python environment."
            ) from exc

        try:
            self._tts: Any = TTS(
                model=self.model_id,
                model_dir=str(self._model_dir),
                auto_download=config.SUPERTONIC_AUTO_DOWNLOAD,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Supertonic model {self.model_id!r} from {self._model_dir}: {exc}"
            ) from exc

        native_sr = getattr(self._tts, "sample_rate", None)
        if isinstance(native_sr, (int, float)) and int(native_sr) > 0:
            self.sample_rate = int(native_sr)
        else:
            self.sample_rate = int(config.SUPERTONIC_SAMPLE_RATE)

        self._available_voices = self._discover_voices()
        self._voice_name = self.resolve_voice(self._voice_name)
        self._voice_style = self._get_voice_style(self._voice_name)

        if _WARMUP_TEXT:
            try:
                self.generate(_WARMUP_TEXT)
            except Exception as exc:
                print(f"[TTS] Supertonic warmup warning: {exc}")

        print(
            f"✅ TTS: Supertonic | model={self.model_id} lang={self._lang} "
            f"voice={self._voice_name} speed={self._speed:.2f} steps={self._total_steps} "
            f"sample_rate={self.sample_rate} offline={not config.SUPERTONIC_AUTO_DOWNLOAD} "
            f"voices={len(self._available_voices)}"
        )

    @property
    def available_voices(self) -> tuple[str, ...]:
        return self._available_voices

    def _discover_voices(self) -> tuple[str, ...]:
        raw = getattr(self._tts, "voice_style_names", None)
        if isinstance(raw, (list, tuple)) and raw:
            names = tuple(str(v).strip() for v in raw if str(v).strip())
            if names:
                return names
        found = list_local_voices(self._model_dir)
        return tuple(found)

    def resolve_voice(self, voice: str | None = None) -> str:
        """Resolve voice name / cross-engine alias against discovered local voices."""
        default_voice = getattr(self, "_voice_name", config.SUPERTONIC_VOICE)
        raw = str(default_voice if voice is None else voice).strip()
        if not raw:
            raw = default_voice

        low = raw.lower()
        if low == "random" and self._available_voices:
            return _random.choice(self._available_voices)

        mapped = _VOICE_ALIASES.get(low, raw)
        if self._available_voices:
            by_lower = {v.lower(): v for v in self._available_voices}
            if mapped.lower() in by_lower:
                return by_lower[mapped.lower()]
            if raw.lower() in by_lower:
                return by_lower[raw.lower()]
            if default_voice.lower() in by_lower:
                return by_lower[default_voice.lower()]
            return self._available_voices[0]
        return mapped

    def _get_voice_style(self, voice_name: str) -> Any:
        cached = self._voice_cache.get(voice_name)
        if cached is not None:
            return cached
        try:
            style = self._tts.get_voice_style(voice_name=voice_name)
        except Exception as exc:
            if voice_name != self._voice_name and self._voice_name in self._voice_cache:
                print(f"[TTS] Supertonic voice {voice_name!r} unavailable ({exc}); using {self._voice_name!r}")
                return self._voice_cache[self._voice_name]
            raise
        self._voice_cache[voice_name] = style
        return style

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
        sample_rate: int | None = None,  # noqa: ARG002 — Supertonic outputs native sample_rate
        total_steps: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize text and return (mono_float32_pcm, actual_sample_rate)."""
        cleaned = _clean_text(text)
        if not cleaned:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        requested_voice = voice if voice is not None else speaker
        eff_voice = self.resolve_voice(requested_voice)
        eff_speed = _clamp_speed(speed, fallback=self._speed)
        eff_steps = _clamp_steps(total_steps, fallback=self._total_steps)
        eff_lang = _select_lang_for_text(cleaned, self._lang if lang is None else lang)

        with self._lock:
            voice_style = self._get_voice_style(eff_voice)
            wav, _duration = self._tts.synthesize(
                text=cleaned,
                voice_style=voice_style,
                lang=eff_lang,
                total_steps=eff_steps,
                speed=eff_speed,
                max_chunk_length=self._max_chunk_length,
                verbose=False,
            )

        return _as_float32_mono(wav), self.sample_rate

    def generate(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
        *,
        speaker: str | None = None,
        sample_rate: int | None = None,
        total_steps: int | None = None,
    ) -> np.ndarray:
        """Synthesize text and return mono float32 PCM (shared backend interface)."""
        arr, _ = self.synthesize(
            text,
            voice=voice,
            speaker=speaker,
            speed=speed,
            lang=lang,
            sample_rate=sample_rate,
            total_steps=total_steps,
        )
        return arr

    def info(self) -> dict[str, Any]:
        return {
            "engine": "supertonic",
            "model_id": self.model_id,
            "model_dir": str(self._model_dir),
            "voice": self._voice_name,
            "available_voices": list(self._available_voices),
            "lang": self._lang,
            "speed": self._speed,
            "total_steps": self._total_steps,
            "max_chunk_length": self._max_chunk_length,
            "sample_rate": self.sample_rate,
            "offline": not config.SUPERTONIC_AUTO_DOWNLOAD,
        }


def load(
    model_id: str | None = None,
    lang: str | None = None,
    voice: str | None = None,
    speed: float | None = None,
    total_steps: int | None = None,
    model_dir: str | Path | None = None,
) -> SupertonicBackend:
    """Entry point used by server.py's TTS backend cache."""
    return SupertonicBackend(
        model_id=model_id,
        lang=lang,
        voice=voice,
        speed=speed,
        total_steps=total_steps,
        model_dir=model_dir,
    )
