"""
config.py — single source of truth for ai-live-orchestrator.

All paths, endpoints, model flags, offline switches, audio/TTS/STT limits,
and session constants live here. Zero hardcoded user paths, model families,
or magic numbers. Values are loaded from environment variables (and an
optional local .env file placed next to this module).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent


# ── optional zero-dependency .env loader ─────────────────────────
def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")


# ── typed env helpers ────────────────────────────────────────────
def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def env_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or default


def env_path(name: str, default: Path) -> Path:
    raw = env_str(name, "")
    if not raw:
        return default
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


# ── offline enforcement ──────────────────────────────────────────
OFFLINE_MODE = env_bool("OFFLINE_MODE", True)
if OFFLINE_MODE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


# ── directories / local caches ───────────────────────────────────
MODELS_DIR = env_path("MODELS_DIR", PROJECT_ROOT / "models")
STATIC_DIR = env_path("STATIC_DIR", PROJECT_ROOT / "static")
HF_HOME = env_path("HF_HOME", MODELS_DIR / ".hf_cache")
TORCH_HOME = env_path("TORCH_HOME", MODELS_DIR / ".torch")
SILERO_CACHE_DIR = env_path("SILERO_CACHE_DIR", MODELS_DIR / "silero")
SUPERTONIC_CACHE_DIR = env_path("SUPERTONIC_CACHE_DIR", MODELS_DIR / "supertonic3")
STT_LOCAL_DIR = env_path("STT_LOCAL_DIR", MODELS_DIR / "stt")

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HOME / "hub"))
os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))
os.environ.setdefault("SILERO_CACHE_DIR", str(SILERO_CACHE_DIR))
os.environ.setdefault("SUPERTONIC_CACHE_DIR", str(SUPERTONIC_CACHE_DIR))


# ── orchestrator HTTP / WS server ────────────────────────────────
SERVER_HOST = env_str("SERVER_HOST", "127.0.0.1")
SERVER_PORT = env_int("SERVER_PORT", 8000)
UVICORN_WS_IMPL = env_str("UVICORN_WS_IMPL", "websockets")
UVICORN_LOG_LEVEL = env_str("UVICORN_LOG_LEVEL", "info")
LAUNCHER_NAME = env_str("LAUNCHER_NAME", "direct")


# ── LLM backend (any OpenAI-compatible local server / llama.cpp) ─
LLM_BACKEND = env_str("LLM_BACKEND", "llama_cpp").lower()
MODEL_PATH = env_str("MODEL_PATH", "")
MMPROJ_PATH = env_str("MMPROJ_PATH", "")
MODEL_LABEL = env_str("MODEL_LABEL", Path(MODEL_PATH).stem if MODEL_PATH else "")

LLAMA_HOST = env_str("LLAMA_HOST", "127.0.0.1")
LLAMA_PORT = env_int("LLAMA_PORT", 8080)
LLAMA_BASE_URL = env_str("LLAMA_BASE_URL", f"http://{LLAMA_HOST}:{LLAMA_PORT}/v1").rstrip("/")
LLAMA_MODEL = env_str("LLAMA_MODEL", env_str("LLAMA_MODEL_ID", "local-model"))
LLAMA_API_KEY = env_str("LLAMA_API_KEY", "no-key")
LLAMA_AUTO_START = env_bool("LLAMA_AUTO_START", False)
LLAMA_SERVER_EXE = env_str("LLAMA_SERVER_EXE", "llama-server.exe" if os.name == "nt" else "llama-server")

LLAMA_CTX_SIZE = env_int("LLAMA_CTX_SIZE", 4096)
LLAMA_THREADS = env_int("LLAMA_THREADS", max(1, (os.cpu_count() or 4) - 2))
LLAMA_THREADS_BATCH = env_int("LLAMA_THREADS_BATCH", LLAMA_THREADS)
LLAMA_BATCH_SIZE = env_int("LLAMA_BATCH_SIZE", 512)
LLAMA_UBATCH_SIZE = env_int("LLAMA_UBATCH_SIZE", 512)
LLAMA_N_GPU_LAYERS = env_str("LLAMA_N_GPU_LAYERS", "auto")
LLAMA_EXTRA_ARGS = env_str("LLAMA_EXTRA_ARGS", "")
LLAMA_MIN_BUILD = env_int("LLAMA_MIN_BUILD", 0)  # 0 = do not reject custom/new builds

LLAMA_STREAMING = env_bool("LLAMA_STREAMING", True)
TEXT_STREAMING = env_bool("TEXT_STREAMING", True)
LLAMA_ENABLE_AUDIO = env_bool("LLAMA_ENABLE_AUDIO", True)
# "auto" = detect via /props; "1" = force on; "0" = force off
LLAMA_SUPPORTS_AUDIO_MODE = env_str("LLAMA_SUPPORTS_AUDIO", "auto").lower()
LLAMA_ENABLE_IMAGES = env_bool("LLAMA_ENABLE_IMAGES", True)
LLAMA_SUPPORTS_VISION_MODE = env_str("LLAMA_SUPPORTS_VISION", "auto").lower()
LLAMA_MAX_IMAGES = env_int("LLAMA_MAX_IMAGES", 4)
LLAMA_HISTORY_TURNS = env_int("LLAMA_HISTORY_TURNS", 12)
LLAMA_ENABLE_CACHE_PRIME = env_bool("LLAMA_ENABLE_CACHE_PRIME", True)

# Timeouts & polling (seconds)
LLAMA_STARTUP_TIMEOUT_S = env_float("LLAMA_STARTUP_TIMEOUT", 240.0)
LLAMA_REQUEST_TIMEOUT_S = env_float("LLAMA_REQUEST_TIMEOUT", 600.0)
LLAMA_PROBE_TIMEOUT_S = env_float("LLAMA_PROBE_TIMEOUT", 4.0)
LLAMA_HEALTH_POLL_INTERVAL_S = env_float("LLAMA_HEALTH_POLL_INTERVAL", 1.0)
LLAMA_CACHE_PRIME_TIMEOUT_S = env_float("LLAMA_CACHE_PRIME_TIMEOUT", 30.0)
LLAMA_SHUTDOWN_TIMEOUT_S = env_float("LLAMA_SHUTDOWN_TIMEOUT", 8.0)
HTTP_ERROR_PREVIEW_BYTES = env_int("HTTP_ERROR_PREVIEW_BYTES", 400)


# ── reasoning / thinking (per-request toggle, OFF by default) ────
# Important: to allow per-request toggle in llama-server, start it with
# --reasoning auto (NOT --reasoning off and NOT --reasoning-budget 0).
REASONING_DEFAULT_ENABLED = env_bool("LLM_ENABLE_THINKING", False)
REASONING_FORMAT_OFF = env_str("LLAMA_REASONING_FORMAT_OFF", "deepseek")
REASONING_FORMAT_ON = env_str("LLAMA_REASONING_FORMAT_ON", "deepseek")
# -1 = unlimited thinking tokens when user clicks brain icon
THINKING_BUDGET_OFF = env_int("LLM_THINKING_BUDGET_OFF", 0)
THINKING_BUDGET_ON = env_int("LLM_THINKING_BUDGET_ON", -1)
REASONING_SEND_TEMPLATE_KWARGS = env_bool("LLM_SEND_TEMPLATE_KWARGS", True)
REASONING_SEND_BUDGET_TOKENS = env_bool("LLM_SEND_BUDGET_TOKENS", True)
# Template markers inspected in GET /props chat_template
REASONING_TEMPLATE_MARKERS = env_csv(
    "REASONING_TEMPLATE_MARKERS",
    ("enable_thinking", "reasoning_content", "[THINK]", "<|channel|>analysis", "<|channel>thought", "<think>"),
)
THINK_TAG_BUFFER_MAX_CHARS = env_int("THINK_TAG_BUFFER_MAX_CHARS", 64)


# ── sampler defaults & validation bounds ─────────────────────────
MAX_OUTPUT_TOKENS_DEFAULT = env_int("LLM_MAX_OUTPUT_TOKENS", 0)
MAX_OUTPUT_TOKENS_MIN = env_int("LLM_MAX_OUTPUT_TOKENS_MIN", 32)
MAX_OUTPUT_TOKENS_MAX = env_int("LLM_MAX_OUTPUT_TOKENS_MAX", 32768)

TEMPERATURE_MIN = env_float("LLM_TEMPERATURE_MIN", 0.0)
TEMPERATURE_MAX = env_float("LLM_TEMPERATURE_MAX", 2.0)
PROB_MIN = env_float("LLM_PROB_MIN", 0.0)
PROB_MAX = env_float("LLM_PROB_MAX", 1.0)
TOP_K_MIN = env_int("LLM_TOP_K_MIN", 0)
TOP_K_MAX = env_int("LLM_TOP_K_MAX", 256)
REPEAT_PENALTY_MIN = env_float("LLM_REPEAT_PENALTY_MIN", 1.0)
REPEAT_PENALTY_MAX = env_float("LLM_REPEAT_PENALTY_MAX", 2.0)
REPEAT_LAST_N_MIN = env_int("LLM_REPEAT_LAST_N_MIN", 0)
REPEAT_LAST_N_MAX = env_int("LLM_REPEAT_LAST_N_MAX", 32768)
SEED_MIN = env_int("LLM_SEED_MIN", 0)
SEED_MAX = env_int("LLM_SEED_MAX", 2_147_483_647)

# Optional advanced samplers (only sent when enabled / non-zero)
OPTIONAL_SAMPLER_KEYS = (
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "repeat_last_n",
    "xtc_probability",
    "xtc_order",
    "top_n_sigma",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
)

DEFAULT_SAMPLER: dict[str, Any] = {
    "temperature": env_float("LLM_TEMPERATURE", 1.0),
    "top_p": env_float("LLM_TOP_P", 0.95),
    "top_k": env_int("LLM_TOP_K", 0),
    "min_p": env_float("LLM_MIN_P", 0.05),
    "typical_p": env_float("LLM_TYPICAL_P", 1.0),
    "repeat_penalty": env_float("LLM_REPEAT_PENALTY", 1.12),
    "repeat_last_n": env_int("LLM_REPEAT_LAST_N", 192),
    "seed": env_int("LLM_SEED", 0),
    "xtc_probability": env_float("LLM_XTC_PROBABILITY", 0.0),
    "xtc_order": env_int("LLM_XTC_ORDER", 0),
    "top_n_sigma": env_float("LLM_TOP_N_SIGMA", 0.0),
    "mirostat": env_int("LLM_MIROSTAT", 0),
    "mirostat_tau": env_float("LLM_MIROSTAT_TAU", 5.0),
    "mirostat_eta": env_float("LLM_MIROSTAT_ETA", 0.1),
}

# Separate sampler overrides for thinking regeneration (optional)
THINKING_TEMPERATURE_DEFAULT = env_float("LLM_THINKING_TEMPERATURE", DEFAULT_SAMPLER["temperature"])


# ── audio format constants ───────────────────────────────────────
AUDIO_DEBUG = env_bool("AUDIO_DEBUG", env_bool("PARLOR_AUDIO_DEBUG", True))
AUDIO_TARGET_SAMPLE_RATE = env_int("AUDIO_TARGET_SAMPLE_RATE", 16000)
AUDIO_CHANNELS = env_int("AUDIO_CHANNELS", 1)
AUDIO_SAMPLE_WIDTH_BYTES = env_int("AUDIO_SAMPLE_WIDTH_BYTES", 2)
WAV_HEADER_BYTES = env_int("WAV_HEADER_BYTES", 44)
INT16_MIN = -32768
INT16_MAX = 32767
INT16_SCALE = 32768.0
MIN_VALID_AUDIO_MS = env_int("MIN_VALID_AUDIO_MS", 120)
MIN_VALID_AUDIO_SAMPLES = (AUDIO_TARGET_SAMPLE_RATE * MIN_VALID_AUDIO_MS) // 1000
MIN_VALID_AUDIO_BYTES = WAV_HEADER_BYTES + MIN_VALID_AUDIO_SAMPLES * AUDIO_SAMPLE_WIDTH_BYTES
AUDIO_TAIL_PAD_SECONDS = env_float("AUDIO_TAIL_PAD_SECONDS", 0.30)


# ── TTS settings ─────────────────────────────────────────────────
TTS_STREAMING = env_bool("TTS_STREAMING", True)
TTS_ENGINE_DEFAULT = env_str("TTS_ENGINE", "silero").lower()
TTS_SENTENCE_STREAMING = env_bool("TTS_SENTENCE_STREAMING", True)
TTS_SPLIT_ON_COMMA = env_bool("TTS_SPLIT_ON_COMMA", False)

TTS_EARLY_CHARS = env_int("TTS_EARLY_CHARS", 32)
TTS_LONG_CHARS = env_int("TTS_LONG_CHARS", 90)
TTS_MAX_CHARS = env_int("TTS_MAX_CHARS", 180)
TTS_FIRST_MIN_SENTENCE_CHARS = env_int("TTS_FIRST_MIN_SENTENCE_CHARS", 10)
TTS_NEXT_MIN_SENTENCE_CHARS = env_int("TTS_NEXT_MIN_SENTENCE_CHARS", 18)
TTS_MIN_CLEAN_CHUNK_CHARS = env_int("TTS_MIN_CLEAN_CHUNK_CHARS", 2)
TTS_BACKGROUND_PRELOAD = env_bool("TTS_BACKGROUND_PRELOAD", True)

# Silero RU
SILERO_MODEL = env_str("SILERO_MODEL", "v5_5_ru")
SILERO_MODEL_PATH = env_str("SILERO_MODEL_PATH", "")
SILERO_SPEAKER = env_str("SILERO_SPEAKER", "xenia")
SILERO_SAMPLE_RATE = env_int("SILERO_SAMPLE_RATE", 24000)
SILERO_ALLOWED_SAMPLE_RATES = (8000, 24000, 48000)
SILERO_ALLOWED_SPEAKERS = ("aidar", "baya", "kseniya", "xenia", "eugene")
SILERO_SPEED = env_float("SILERO_SPEED", 1.0)
SILERO_SPEED_MIN = env_float("SILERO_SPEED_MIN", 0.85)
SILERO_SPEED_MAX = env_float("SILERO_SPEED_MAX", 1.20)
SILERO_PUT_ACCENT = env_bool("SILERO_PUT_ACCENT", True)
SILERO_PUT_YO = env_bool("SILERO_PUT_YO", True)
SILERO_USE_HUB = env_bool("SILERO_USE_HUB", False)
SILERO_OFFLINE = env_bool("SILERO_OFFLINE", OFFLINE_MODE)
SILERO_MIN_MODEL_BYTES = env_int("SILERO_MIN_MODEL_BYTES", 1024 * 1024)
SILERO_THREADS = env_int("TTS_THREADS", 2)
SILERO_MAX_THREADS = env_int("SILERO_MAX_THREADS", 8)
SILERO_PEAK_RENORM_THRESHOLD = env_float("SILERO_PEAK_RENORM_THRESHOLD", 1.05)

# Supertonic
SUPERTONIC_MODEL = env_str("SUPERTONIC_MODEL", "supertonic-3")
SUPERTONIC_LANG = env_str("TTS_LANG", "auto")
SUPERTONIC_VOICE = env_str("TTS_VOICE", "F4")
SUPERTONIC_SPEED = env_float("TTS_SPEED", 1.0)
SUPERTONIC_STEPS = env_int("TTS_STEPS", 3)
SUPERTONIC_SAMPLE_RATE = env_int("SUPERTONIC_SAMPLE_RATE", 44100)
SUPERTONIC_MAX_CHUNK_LENGTH = env_int("SUPERTONIC_MAX_CHUNK_LENGTH", 300)
SUPERTONIC_AUTO_DOWNLOAD = env_bool("SUPERTONIC_AUTO_DOWNLOAD", not OFFLINE_MODE)


# ── STT settings (faster-whisper / optional sherpa-onnx / gigaam) ─
STT_ENGINE = env_str("STT_ENGINE", "faster_whisper").lower()
STT_MODEL = env_str("STT_MODEL", "small")
STT_LANG = env_str("STT_LANG", "ru") or None
STT_COMPUTE_TYPE = env_str("STT_COMPUTE_TYPE", "int8")
STT_BEAM_SIZE = env_int("STT_BEAM_SIZE", 2)
STT_VAD_ENABLE = env_bool("STT_VAD_ENABLE", True)
STT_VAD_SILENCE_MS = env_int("STT_VAD_SILENCE_MS", 450)
STT_DEVICE = env_str("STT_DEVICE", "cpu")
STT_THREADS = env_int("STT_THREADS", 2)
STT_OFFLINE = env_bool("STT_OFFLINE", OFFLINE_MODE)
STT_MIN_SAMPLES = env_int("STT_MIN_SAMPLES", MIN_VALID_AUDIO_SAMPLES)
STT_PRELOAD = env_bool("STT_PRELOAD", True)

# Optional local ONNX ASR model dir (e.g. GigaAM v3 / Parakeet via sherpa-onnx)
SHERPA_MODEL_DIR = env_str("SHERPA_MODEL_DIR", "")
SHERPA_MODEL_TYPE = env_str("SHERPA_MODEL_TYPE", "auto")  # auto|transducer|nemo_ctc|paraformer
SHERPA_PROVIDER = env_str("SHERPA_PROVIDER", "cpu")


# ── session / context / token estimation ─────────────────────────
MAX_SESSIONS = env_int("MAX_SESSIONS", 64)
MAX_EXTRA_CONTEXT_CHARS = env_int("MAX_EXTRA_CONTEXT_CHARS", 16000)
MAX_HISTORY_MSG_CHARS = env_int("MAX_HISTORY_MSG_CHARS", 3000)
MAX_HISTORY_USER_SAVE_CHARS = env_int("MAX_HISTORY_USER_SAVE_CHARS", 2000)
MAX_HISTORY_ASSISTANT_SAVE_CHARS = env_int("MAX_HISTORY_ASSISTANT_SAVE_CHARS", 4000)
MAX_CHAT_ID_LEN = env_int("MAX_CHAT_ID_LEN", 80)
MAX_IMAGE_SOURCE_LEN = env_int("MAX_IMAGE_SOURCE_LEN", 40)
PROMPT_HASH_HEX_LEN = env_int("PROMPT_HASH_HEX_LEN", 12)

TOKENS_PER_CHAR_DIVISOR = env_int("TOKENS_PER_CHAR_DIVISOR", 4)
MESSAGE_TOKEN_OVERHEAD = env_int("MESSAGE_TOKEN_OVERHEAD", 8)
IMAGE_TOKEN_ESTIMATE = env_int("IMAGE_TOKEN_ESTIMATE", 300)
AUDIO_BYTES_PER_SECOND = AUDIO_TARGET_SAMPLE_RATE * AUDIO_SAMPLE_WIDTH_BYTES
AUDIO_TOKENS_PER_SECOND = env_int("AUDIO_TOKENS_PER_SECOND", 32)
CONTEXT_HEADROOM_MIN = env_int("CONTEXT_HEADROOM_MIN", 512)
CONTEXT_HEADROOM_MAX = env_int("CONTEXT_HEADROOM_MAX", 2000)
CONTEXT_HEADROOM_DIVISOR = env_int("CONTEXT_HEADROOM_DIVISOR", 8)
CONTEXT_HEADROOM = max(CONTEXT_HEADROOM_MIN, min(CONTEXT_HEADROOM_MAX, LLAMA_CTX_SIZE // max(1, CONTEXT_HEADROOM_DIVISOR)))
HISTORY_MIN_ROTATE_LEN = env_int("HISTORY_MIN_ROTATE_LEN", 3)
HISTORY_ROTATE_KEEP_NUM = env_int("HISTORY_ROTATE_KEEP_NUM", 3)
HISTORY_ROTATE_KEEP_DEN = env_int("HISTORY_ROTATE_KEEP_DEN", 4)


# ── optional talking head avatar ─────────────────────────────────
TALKING_HEAD_ENABLED = env_bool("TALKING_HEAD_ENABLED", False)
TALKING_HEAD_WS = env_str("TALKING_HEAD_WS", "ws://127.0.0.1:8001")
TALKING_HEAD_OPEN_TIMEOUT_S = env_float("TALKING_HEAD_OPEN_TIMEOUT", 1.5)
TALKING_HEAD_CLOSE_TIMEOUT_S = env_float("TALKING_HEAD_CLOSE_TIMEOUT", 1.0)


# ── prompts ──────────────────────────────────────────────────────
DEFAULT_SYSTEM_PROMPT = env_str(
    "SYSTEM_PROMPT",
    (
        "Ты — голосовой ИИ-ассистент. Отвечай естественно, напрямую и по текущему сообщению пользователя. "
        "Всегда учитывай предыдущие сообщения чата. "
        "Если вопрос простой — отвечай коротко; если пользователь просит объяснить, перечислить или продолжить — отвечай полно. "
        "Обычно говори по-русски, но если пользователь пишет или говорит на другом языке — отвечай на нём. "
        "Не выводи служебные или XML-теги."
    ),
)

DEFAULT_AUDIO_PROMPT = env_str("DEFAULT_AUDIO_PROMPT", "Прослушай аудио пользователя и ответь на него.")
DEFAULT_IMAGE_PROMPT = env_str("DEFAULT_IMAGE_PROMPT", "Посмотри на изображение и ответь на запрос.")
DEFAULT_CONTINUE_PROMPT = env_str("DEFAULT_CONTINUE_PROMPT", "Продолжи разговор по последней реплике.")


def public_defaults() -> dict[str, Any]:
    """Safe subset of runtime defaults exposed to the UI via /api/status."""
    return {
        "backend": LLM_BACKEND,
        "model_label": MODEL_LABEL or LLAMA_MODEL,
        "model": LLAMA_MODEL,
        "launcher_name": LAUNCHER_NAME,
        "offline_mode": OFFLINE_MODE,
        "text_streaming": TEXT_STREAMING,
        "llama_streaming": LLAMA_STREAMING,
        "tts_streaming": TTS_STREAMING,
        "tts_engine": TTS_ENGINE_DEFAULT,
        "silero_speaker": SILERO_SPEAKER,
        "silero_speed": SILERO_SPEED,
        "silero_sample_rate": SILERO_SAMPLE_RATE,
        "silero_model": SILERO_MODEL,
        "supertonic_voice": SUPERTONIC_VOICE,
        "stt_engine": STT_ENGINE,
        "stt_model": STT_MODEL,
        "stt_lang": STT_LANG or "auto",
        "ctx_size": LLAMA_CTX_SIZE,
        "history_turns": LLAMA_HISTORY_TURNS,
        "reasoning_default_enabled": REASONING_DEFAULT_ENABLED,
        "sampler": {
            "temperature": DEFAULT_SAMPLER["temperature"],
            "top_p": DEFAULT_SAMPLER["top_p"],
            "top_k": DEFAULT_SAMPLER["top_k"],
            "max_output_tokens": MAX_OUTPUT_TOKENS_DEFAULT,
        },
        "bounds": {
            "temperature_min": TEMPERATURE_MIN,
            "temperature_max": TEMPERATURE_MAX,
            "prob_min": PROB_MIN,
            "prob_max": PROB_MAX,
            "top_k_min": TOP_K_MIN,
            "top_k_max": TOP_K_MAX,
            "max_output_tokens_min": MAX_OUTPUT_TOKENS_MIN,
            "max_output_tokens_max": MAX_OUTPUT_TOKENS_MAX,
            "silero_speed_min": SILERO_SPEED_MIN,
            "silero_speed_max": SILERO_SPEED_MAX,
        },
        "audio": {
            "target_sample_rate": AUDIO_TARGET_SAMPLE_RATE,
            "wav_header_bytes": WAV_HEADER_BYTES,
            "min_valid_ms": MIN_VALID_AUDIO_MS,
        },
    }
