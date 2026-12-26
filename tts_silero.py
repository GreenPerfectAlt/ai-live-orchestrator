"""
tts_silero.py — strictly offline-first Silero TTS backend (torch, CPU).

Key improvements over the legacy version:
- Single source of truth: all defaults, limits, speakers, sample rates,
  paths, and offline flags come from config.py (zero hardcoded magic numbers).
- Strict offline mode (config.SILERO_OFFLINE=True by default): never touches
  the network, torch.hub remotes, or download_url_to_file. Checks direct
  file paths, config.SILERO_MODEL_PATH, config.SILERO_CACHE_DIR, and an
  already-cached local torch.hub directory (source="local").
- Dynamic per-call speaker, speed, and sample_rate in generate()/synthesize()
  so changing voice or speed never reloads the PyTorch .pt model into RAM.
- Pitch-preserving pure-NumPy WSOLA time-stretch (no chipmunk/robot pitch
  shift from np.interp); bypassed cleanly at speed ~= 1.0.
- Speakable-text guard so empty or punctuation-only chunks never crash or
  emit vocoder noise.
- Dynamic speaker discovery from the loaded model's `speakers` attribute
  when available (falls back to config.SILERO_ALLOWED_SPEAKERS).
"""
from __future__ import annotations

import random as _random
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

import config

_SPACE_RE = re.compile(r"\s+")
# Markdown / control glyphs the vocoder would otherwise try to pronounce.
_CONTROL_RE = re.compile(r"[#*_`<>|{}\[\]\'\"]+")
_HAS_SPEAKABLE_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TERMINAL_PUNCT = ".!?…,:;"

# Convenient cross-engine voice aliases (e.g. when switching from Supertonic).
_SPEAKER_ALIASES: dict[str, str] = {
    "f4": "baya",
    "f3": "xenia",
    "f2": "kseniya",
    "f1": "baya",
    "m1": "aidar",
    "m2": "eugene",
    "female": "xenia",
    "male": "aidar",
}

# Constants (no magic numbers inline)
_SPEED_IDENTITY_EPS = 0.01
_MIN_STRETCH_SAMPLES = 4
_WSOLA_WINDOW_MS = 32.0
_WSOLA_HOP_DIVISOR = 2
_WSOLA_SEARCH_MS = 12.0
_WSOLA_MIN_WINDOW = 64
_WSOLA_MIN_SEARCH = 8
_WSOLA_EPS = 1e-8
_NORM_APPLY_FLOOR = 1e-4
_INTEROP_THREADS = 1
_HUB_CACHE_PREFIX = "snakers4_silero-models"

# Optional remote settings — NEVER touched when config.SILERO_OFFLINE is True.
_SILERO_LANG = config.env_str("SILERO_LANG", "ru")
_SILERO_MODEL_URL = config.env_str("SILERO_MODEL_URL", "")
_SILERO_MODEL_URL_TEMPLATE = config.env_str(
    "SILERO_MODEL_URL_TEMPLATE",
    "https://models.silero.ai/models/tts/{lang}/{model_id}.pt",
)
_SILERO_HUB_REPO = config.env_str("SILERO_HUB_REPO", "snakers4/silero-models")
_SILERO_HUB_MODEL = config.env_str("SILERO_HUB_MODEL", "silero_tts")
_SILERO_WARMUP_TEXT = config.env_str("SILERO_WARMUP_TEXT", "Привет.")


def _clean_text(text: str) -> str:
    """Normalize text for the vocoder; return '' if nothing speakable remains."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("—", "-").replace("–", "-")
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned or not _HAS_SPEAKABLE_RE.search(cleaned):
        return ""
    if cleaned[-1] not in _TERMINAL_PUNCT:
        cleaned += "."
    return cleaned


def _as_float32_mono(audio: Any) -> np.ndarray:
    """Coerce any torch/numpy output shape to contiguous 1-D float32 in [-1, 1]."""
    try:
        import torch

        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
    except Exception:
        pass
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > config.SILERO_PEAK_RENORM_THRESHOLD:
        arr = arr / peak
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def clamp_speed(speed: float | None) -> float:
    """Clamp requested speed to configured [SILERO_SPEED_MIN, SILERO_SPEED_MAX]."""
    try:
        val = float(config.SILERO_SPEED if speed is None else speed)
    except (TypeError, ValueError):
        val = config.SILERO_SPEED
    if not np.isfinite(val):
        val = config.SILERO_SPEED
    return float(max(config.SILERO_SPEED_MIN, min(config.SILERO_SPEED_MAX, val)))


def time_stretch_wsola(audio: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Pitch-preserving pure-NumPy WSOLA time-stretch for mono float32 speech.

    speed > 1.0 speeds up (shorter duration, same pitch).
    speed < 1.0 slows down (longer duration, same pitch).
    """
    if sample_rate <= 0:
        return audio
    eff_speed = clamp_speed(speed)
    if abs(eff_speed - 1.0) < _SPEED_IDENTITY_EPS:
        if isinstance(audio, np.ndarray) and audio.dtype == np.float32 and audio.ndim == 1:
            return audio
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < _MIN_STRETCH_SAMPLES:
        return arr

    win = max(_WSOLA_MIN_WINDOW, int(round(sample_rate * (_WSOLA_WINDOW_MS / 1000.0))))
    if win % _WSOLA_HOP_DIVISOR != 0:
        win += 1
    if arr.size <= win:
        return arr

    syn_hop = win // _WSOLA_HOP_DIVISOR
    ana_hop = syn_hop * eff_speed
    search = max(_WSOLA_MIN_SEARCH, int(round(sample_rate * (_WSOLA_SEARCH_MS / 1000.0))))

    out_len = max(1, int(round(arr.size / eff_speed)))
    max_in = arr.size - win

    # Shifted squared-sine window: strictly > 0 everywhere and satisfies exact
    # COLA (w[n] + w[n + win/2] == 1.0) at 50% overlap.
    n = np.arange(win, dtype=np.float32)
    window = (np.sin(np.pi * (n + 0.5) / float(win)) ** 2).astype(np.float32)

    out_buf = np.zeros(out_len + win, dtype=np.float32)
    norm_buf = np.zeros(out_len + win, dtype=np.float32)

    # First frame anchored at start of signal
    out_buf[:win] += arr[:win] * window
    norm_buf[:win] += window
    prev_in_pos = 0

    k = 1
    while True:
        out_pos = k * syn_hop
        if out_pos >= out_len:
            break

        target_pos = int(round(k * ana_hop))
        target_pos = max(0, min(max_in, target_pos))

        ref_pos = prev_in_pos + syn_hop
        best_cand = target_pos
        if 0 <= ref_pos and ref_pos + syn_hop <= arr.size:
            ref_ov = arr[ref_pos:ref_pos + syn_hop]
            ref_energy = float(np.dot(ref_ov, ref_ov))
            if ref_energy > _WSOLA_EPS:
                lo = max(0, target_pos - search)
                hi = min(max_in, target_pos + search)
                if hi > lo:
                    region = arr[lo:hi + syn_hop]
                    corr = np.correlate(region, ref_ov, mode="valid")
                    sq = region * region
                    csum = np.empty(sq.size + 1, dtype=np.float64)
                    csum[0] = 0.0
                    np.cumsum(sq, dtype=np.float64, out=csum[1:])
                    cand_energies = csum[syn_hop:syn_hop + corr.size] - csum[:corr.size]
                    denom = np.sqrt(np.maximum(cand_energies, 0.0) * ref_energy) + _WSOLA_EPS
                    score = corr / denom
                    best_cand = lo + int(np.argmax(score))

        grain = arr[best_cand:best_cand + win]
        out_buf[out_pos:out_pos + win] += grain * window
        norm_buf[out_pos:out_pos + win] += window
        prev_in_pos = best_cand
        k += 1

    valid = norm_buf > _NORM_APPLY_FLOOR
    out_buf[valid] /= norm_buf[valid]
    result = out_buf[:out_len]
    return np.ascontiguousarray(np.clip(result, -1.0, 1.0), dtype=np.float32)


def list_local_models() -> list[str]:
    """List local .pt checkpoints available in config.SILERO_CACHE_DIR."""
    cache = config.SILERO_CACHE_DIR
    if not cache.is_dir():
        return []
    return sorted(
        p.name
        for p in cache.glob("*.pt")
        if p.is_file() and p.stat().st_size >= config.SILERO_MIN_MODEL_BYTES
    )


def _find_local_package(model_id: str) -> tuple[Path | None, list[Path]]:
    """Locate a valid local torch.package .pt file without network access."""
    searched: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        resolved = path.expanduser()
        if resolved not in seen:
            seen.add(resolved)
            searched.append(resolved)

    raw_id = str(model_id or "").strip()
    if raw_id:
        p = Path(raw_id)
        if p.suffix.lower() == ".pt" or p.is_file():
            _add(p if p.is_absolute() else (config.PROJECT_ROOT / p))
        else:
            _add(config.SILERO_CACHE_DIR / f"{raw_id}.pt")
            _add(config.SILERO_CACHE_DIR / raw_id)

    if config.SILERO_MODEL_PATH:
        explicit = Path(config.SILERO_MODEL_PATH).expanduser()
        if not explicit.is_absolute():
            explicit = (config.PROJECT_ROOT / explicit).resolve()
        # Use SILERO_MODEL_PATH when model_id is default or matches the file stem/name.
        if (
            not raw_id
            or raw_id == config.SILERO_MODEL
            or raw_id == explicit.stem
            or raw_id == explicit.name
        ):
            _add(explicit)

    for candidate in searched:
        if candidate.is_file():
            try:
                if candidate.stat().st_size >= config.SILERO_MIN_MODEL_BYTES:
                    return candidate, searched
            except OSError:
                continue
    return None, searched


def _find_local_hub_repo() -> Path | None:
    """Return a warm local torch.hub silero-models directory if present."""
    hub_dir = config.TORCH_HOME / "hub"
    if not hub_dir.is_dir():
        return None
    matches = sorted(
        p for p in hub_dir.iterdir() if p.is_dir() and _HUB_CACHE_PREFIX in p.name.lower()
    )
    return matches[0] if matches else None


class SileroBackend:
    """Thread-safe Silero TTS backend with runtime speaker/speed/rate switching."""

    def __init__(
        self,
        model_id: str | None = None,
        speaker: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> None:
        self.model_id = str(model_id or config.SILERO_MODEL).strip() or config.SILERO_MODEL
        self.put_accent = config.SILERO_PUT_ACCENT
        self.put_yo = config.SILERO_PUT_YO
        self.model_path: str = ""
        self._lock = threading.Lock()

        self._torch = self._import_torch()
        self._model = self._load_model()
        try:
            self._model.to("cpu")
            self._model.eval()
        except Exception:
            pass

        self._speakers = self._detect_speakers()
        self.sample_rate = self.resolve_sample_rate(sample_rate)
        self.speaker = self.resolve_speaker(speaker)
        self.speed = clamp_speed(speed)

        if _SILERO_WARMUP_TEXT:
            try:
                self.generate(_SILERO_WARMUP_TEXT)
            except Exception as exc:
                print(f"[TTS] Silero warmup warning: {exc}")

        print(
            f"✅ TTS: Silero | model={self.model_id} speaker={self.speaker} "
            f"sample_rate={self.sample_rate} speed={self.speed:.2f} "
            f"offline={config.SILERO_OFFLINE} speakers={len(self._speakers)}"
        )

    @property
    def available_speakers(self) -> tuple[str, ...]:
        return self._speakers

    def _detect_speakers(self) -> tuple[str, ...]:
        raw = getattr(self._model, "speakers", None)
        if isinstance(raw, (list, tuple)) and raw:
            found = tuple(str(s).strip().lower() for s in raw if str(s).strip())
            if found:
                return found
        return tuple(s.lower() for s in config.SILERO_ALLOWED_SPEAKERS)

    def resolve_speaker(self, speaker: str | None = None) -> str:
        """Normalize speaker alias against the loaded model's speakers."""
        default_spk = getattr(self, "speaker", config.SILERO_SPEAKER)
        raw = str(default_spk if speaker is None else speaker).strip().lower()
        if not raw:
            raw = config.SILERO_SPEAKER.lower()
        raw = _SPEAKER_ALIASES.get(raw, raw)
        if raw == "random":
            return _random.choice(self._speakers)
        if raw in self._speakers:
            return raw
        if default_spk in self._speakers:
            return default_spk
        return self._speakers[0]

    def resolve_sample_rate(self, sample_rate: int | None = None) -> int:
        """Validate requested sample rate against config.SILERO_ALLOWED_SAMPLE_RATES."""
        fallback = getattr(self, "sample_rate", config.SILERO_SAMPLE_RATE)
        try:
            rate = int(fallback if sample_rate is None else sample_rate)
        except (TypeError, ValueError):
            rate = fallback
        if rate in config.SILERO_ALLOWED_SAMPLE_RATES:
            return rate
        if config.SILERO_SAMPLE_RATE in config.SILERO_ALLOWED_SAMPLE_RATES:
            return config.SILERO_SAMPLE_RATE
        return config.SILERO_ALLOWED_SAMPLE_RATES[0]

    def resolve_speed(self, speed: float | None = None) -> float:
        fallback = getattr(self, "speed", config.SILERO_SPEED)
        return clamp_speed(fallback if speed is None else speed)

    def _import_torch(self) -> Any:
        import torch

        threads = max(1, min(config.SILERO_THREADS, config.SILERO_MAX_THREADS))
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(_INTEROP_THREADS)
        except Exception:
            pass
        try:
            torch.hub.set_dir(str(config.TORCH_HOME))
        except Exception:
            pass
        return torch

    def _try_direct_package(self, model_path: Path) -> Any:
        importer = self._torch.package.PackageImporter(str(model_path))
        return importer.load_pickle("tts_models", "model")

    def _try_torch_hub_local(self, local_repo: Path) -> Any:
        kwargs: dict[str, Any] = {
            "repo_or_dir": str(local_repo),
            "model": _SILERO_HUB_MODEL,
            "source": "local",
            "language": _SILERO_LANG,
            "speaker": self.model_id,
        }
        result = self._torch.hub.load(**kwargs)
        return result[0] if isinstance(result, (list, tuple)) else result

    def _try_torch_hub_remote(self) -> Any:
        kwargs: dict[str, Any] = {
            "repo_or_dir": _SILERO_HUB_REPO,
            "model": _SILERO_HUB_MODEL,
            "language": _SILERO_LANG,
            "speaker": self.model_id,
        }
        try:
            result = self._torch.hub.load(**kwargs, trust_repo=True)
        except TypeError:
            result = self._torch.hub.load(**kwargs)
        return result[0] if isinstance(result, (list, tuple)) else result

    def _load_model(self) -> Any:
        config.SILERO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        local_pkg, searched = _find_local_package(self.model_id)

        # 1) Local torch.package file (primary strictly-offline path).
        if local_pkg is not None:
            print(f"[TTS] Loading Silero local package: {local_pkg}")
            model = self._try_direct_package(local_pkg)
            self.model_path = str(local_pkg)
            return model

        # 2) Already-cached local torch.hub repo (still strictly offline).
        local_repo = _find_local_hub_repo()
        if local_repo is not None:
            try:
                print(f"[TTS] Loading Silero from local hub cache: {local_repo}")
                model = self._try_torch_hub_local(local_repo)
                self.model_path = str(local_repo)
                return model
            except Exception as exc:
                print(f"[TTS] Local torch.hub cache failed: {exc}")

        # 3) Strictly offline: fail immediately with clear diagnostic message.
        if config.SILERO_OFFLINE:
            present = list_local_models()
            searched_txt = ", ".join(str(p) for p in searched) or str(config.SILERO_CACHE_DIR)
            present_txt = ", ".join(present) if present else "none"
            raise FileNotFoundError(
                f"Silero model {self.model_id!r} not found locally (SILERO_OFFLINE=1). "
                f"Searched: [{searched_txt}]. Available in {config.SILERO_CACHE_DIR}: [{present_txt}]. "
                "Place the .pt file in SILERO_CACHE_DIR or set SILERO_MODEL_PATH."
            )

        # 4) Online fallback (only when SILERO_OFFLINE=0 explicitly).
        if config.SILERO_USE_HUB:
            try:
                print("[TTS] Loading Silero via remote torch.hub (SILERO_OFFLINE=0)...")
                model = self._try_torch_hub_remote()
                self.model_path = _SILERO_HUB_REPO
                return model
            except Exception as exc:
                print(f"[TTS] Remote torch.hub failed: {exc}")

        target = config.SILERO_CACHE_DIR / f"{self.model_id}.pt"
        url = _SILERO_MODEL_URL or _SILERO_MODEL_URL_TEMPLATE.format(lang=_SILERO_LANG, model_id=self.model_id)
        print(f"[TTS] Downloading Silero model (SILERO_OFFLINE=0): {url}")
        self._torch.hub.download_url_to_file(url, str(target), progress=True)
        model = self._try_direct_package(target)
        self.model_path = str(target)
        return model

    def synthesize(
        self,
        text: str,
        *,
        speaker: str | None = None,
        speed: float | None = None,
        sample_rate: int | None = None,
        lang: str | None = None,  # noqa: ARG002 — accepted for shared TTS interface
    ) -> tuple[np.ndarray, int]:
        """Synthesize text and return (mono_float32_pcm, actual_sample_rate)."""
        cleaned = _clean_text(text)
        eff_rate = self.resolve_sample_rate(sample_rate)
        if not cleaned:
            return np.zeros(0, dtype=np.float32), eff_rate

        eff_speaker = self.resolve_speaker(speaker)
        eff_speed = self.resolve_speed(speed)

        with self._lock:
            with self._torch.inference_mode():
                try:
                    raw_audio = self._model.apply_tts(
                        text=cleaned,
                        speaker=eff_speaker,
                        sample_rate=eff_rate,
                        put_accent=self.put_accent,
                        put_yo=self.put_yo,
                    )
                except TypeError:
                    raw_audio = self._model.apply_tts(
                        text=cleaned,
                        speaker=eff_speaker,
                        sample_rate=eff_rate,
                    )

        arr = _as_float32_mono(raw_audio)
        if arr.size > 0:
            arr = time_stretch_wsola(arr, eff_rate, eff_speed)
        return arr, eff_rate

    def generate(
        self,
        text: str,
        *,
        speaker: str | None = None,
        speed: float | None = None,
        sample_rate: int | None = None,
        lang: str | None = None,
    ) -> np.ndarray:
        """Synthesize text and return mono float32 PCM (shared backend interface)."""
        arr, _ = self.synthesize(
            text,
            speaker=speaker,
            speed=speed,
            sample_rate=sample_rate,
            lang=lang,
        )
        return arr

    def info(self) -> dict[str, Any]:
        return {
            "engine": "silero",
            "model_id": self.model_id,
            "model_path": self.model_path,
            "speaker": self.speaker,
            "available_speakers": list(self._speakers),
            "sample_rate": self.sample_rate,
            "allowed_sample_rates": list(config.SILERO_ALLOWED_SAMPLE_RATES),
            "speed": self.speed,
            "offline": config.SILERO_OFFLINE,
        }


def load(
    model_id: str | None = None,
    speaker: str | None = None,
    sample_rate: int | None = None,
    speed: float | None = None,
) -> SileroBackend:
    """Entry point used by server.py's TTS backend cache."""
    return SileroBackend(
        model_id=model_id,
        speaker=speaker,
        sample_rate=sample_rate,
        speed=speed,
    )
