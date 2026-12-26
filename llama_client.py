"""
llama_client.py — OpenAI-compatible local LLM client + llama-server lifecycle.

Key improvements over the original monolith/duplicate:
- Zero hardcoded model names, paths, or magic numbers (reads from config.py).
- Full URL parsing (http/https, custom base paths, IPv6) for llama-server,
  Ollama, vLLM, LM Studio, LiteRT-LM, or any OpenAI-compatible endpoint.
- Strict /health == 200 readiness check (never treats 503 as ready), with
  fallback to <base>/models for non-llama servers.
- Live capability probing via GET /props?autoload=0 (modalities.vision,
  modalities.audio, modalities.video, n_ctx, chat_template, chat_template_caps)
  without guessing from filenames.
- Per-request thinking toggle: sends chat_template_kwargs.enable_thinking,
  thinking_budget_tokens, and reasoning_format cleanly (no global --reasoning off).
- Boundary-safe StreamingThinkFilter so tags split across SSE chunks
  ("<", "think", ">", "<|channel>thought...<channel|>", etc.) are routed
  to on_reasoning without leaking into visible text or TTS.
- Thread-safe ChatStream.cancel() using socket shutdown (with on_reasoning fix).
"""
from __future__ import annotations

import http.client
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import config

_proc: subprocess.Popen[bytes] | None = None
_proc_lock = threading.Lock()
_active_model: str = ""
_active_mmproj: str = ""
_caps_lock = threading.Lock()
_cached_caps: ModelCapabilities | None = None

# Reasoning block markers: (open_tag, close_tag)
_THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|channel>thought", "<channel|>"),
    ("<|channel|>analysis", "<|end|>"),
    ("<|channel|>thought", "<|end|>"),
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<analysis>", "</analysis>"),
    ("<reasoning>", "</reasoning>"),
    ("[THINK]", "[/THINK]"),
)

_ORPHAN_TAG_RE = re.compile(
    r"(?:<channel\|>|<\|channel>|<\|end\|>|<\|turn\|>|<turn\|>|<\|tool\|>|<tool\|>"
    r"|</?(?:think|thought|analysis|reasoning|tool_call|tool_response|channel)[^>]*>"
    r"|\[/?THINK\])",
    re.IGNORECASE,
)

# Sampler keys that are meaningful only when > 0 (omitted at 0 for backend compatibility)
_POSITIVE_ONLY_SAMPLER_KEYS = frozenset({
    "top_k",
    "xtc_probability",
    "xtc_order",
    "top_n_sigma",
    "mirostat",
    "seed",
})
_MIROSTAT_EXTRA_KEYS = frozenset({"mirostat_tau", "mirostat_eta"})


@dataclass
class ParsedEndpoint:
    scheme: str
    host: str
    port: int
    base_path: str      # e.g. "/v1" or ""
    server_root: str    # e.g. "" or "/api" when base_path is "/api/v1"


@dataclass
class ModelCapabilities:
    backend: str = "llama_cpp"
    model_id: str = ""
    model_label: str = ""
    supports_vision: bool = False
    supports_audio: bool = False
    supports_video: bool = False
    supports_thinking: bool = False
    reasoning_effort_levels: list[str] = field(default_factory=list)
    n_ctx: int = 0
    build_info: str = ""
    voices: list[str] = field(default_factory=list)
    source: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_endpoint(url: str | None = None) -> ParsedEndpoint:
    """Parse LLAMA_BASE_URL into scheme, host, port, base path, and server root."""
    raw = (url or config.LLAMA_BASE_URL).strip().rstrip("/")
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urlsplit(raw)
    scheme = (parts.scheme or "http").lower()
    host = parts.hostname or config.LLAMA_HOST
    if parts.port is not None:
        port = parts.port
    else:
        port = 443 if scheme == "https" else 80
    base_path = parts.path.rstrip("/")
    if base_path.endswith("/v1"):
        server_root = base_path[:-3].rstrip("/")
    else:
        server_root = base_path
    return ParsedEndpoint(
        scheme=scheme,
        host=host,
        port=port,
        base_path=base_path,
        server_root=server_root,
    )


def _join_path(prefix: str, suffix: str) -> str:
    clean_suffix = suffix if suffix.startswith("/") else f"/{suffix}"
    if not prefix:
        return clean_suffix
    return f"{prefix.rstrip('/')}{clean_suffix}"


def _connect(timeout: float, endpoint: ParsedEndpoint | None = None) -> http.client.HTTPConnection:
    ep = endpoint or parse_endpoint()
    if ep.scheme == "https":
        return http.client.HTTPSConnection(ep.host, ep.port, timeout=timeout)
    return http.client.HTTPConnection(ep.host, ep.port, timeout=timeout)


def _auth_headers(include_json: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if include_json:
        headers["Content-Type"] = "application/json"
    key = config.LLAMA_API_KEY
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _http_get_json(path: str, timeout: float | None = None) -> tuple[int, dict[str, Any] | None]:
    ep = parse_endpoint()
    conn: http.client.HTTPConnection | None = None
    try:
        conn = _connect(timeout or config.LLAMA_PROBE_TIMEOUT_S, ep)
        conn.request("GET", path, headers=_auth_headers(include_json=False))
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return resp.status, None
        if not raw:
            return resp.status, {}
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return resp.status, data if isinstance(data, dict) else {}
    except (OSError, ValueError, http.client.HTTPException):
        return 0, None
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def is_managed() -> bool:
    with _proc_lock:
        return config.LLAMA_AUTO_START and _proc is not None


def model_label() -> str:
    with _caps_lock:
        if _cached_caps and _cached_caps.model_label:
            return _cached_caps.model_label
    if config.MODEL_LABEL:
        return config.MODEL_LABEL
    if config.MODEL_PATH:
        return Path(config.MODEL_PATH).stem
    return config.LLAMA_MODEL


def server_command() -> list[str]:
    """Locate standalone llama-server or unified `llama serve` binary."""
    exe = config.LLAMA_SERVER_EXE.strip().strip('"')
    if exe:
        exe_path = Path(exe).expanduser()
        if exe_path.is_file():
            return [str(exe_path)]
        found_on_path = shutil.which(exe)
        if found_on_path:
            return [found_on_path]
    standalone = shutil.which("llama-server")
    if standalone:
        return [standalone]
    unified = shutil.which("llama")
    if unified:
        return [unified, "serve"]
    raise RuntimeError(
        f"llama-server executable not found ({config.LLAMA_SERVER_EXE!r}). "
        "Set LLAMA_SERVER_EXE or add it to PATH."
    )


def check_build(cmd: list[str], floor: int | None = None) -> int | None:
    """Optionally enforce a minimum llama.cpp build number (0 = skip check)."""
    min_build = config.LLAMA_MIN_BUILD if floor is None else floor
    try:
        out = subprocess.run(
            [cmd[0], "--version"],
            capture_output=True,
            text=True,
            timeout=config.LLAMA_PROBE_TIMEOUT_S,
        )
        m = re.search(r"version:\s*(\d+)", (out.stderr or "") + (out.stdout or ""))
    except (OSError, subprocess.SubprocessError):
        return None
    build = int(m.group(1)) if m else None
    if min_build > 0 and build is not None and 0 < build < min_build:
        raise RuntimeError(
            f"llama.cpp build {build} is below configured LLAMA_MIN_BUILD={min_build}."
        )
    return build


def _find_mmproj(model_path: str) -> str:
    """Resolve explicit MMPROJ_PATH first; else look beside the model file."""
    explicit = config.MMPROJ_PATH.strip().strip('"')
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_absolute():
            p = (config.PROJECT_ROOT / p).resolve()
        return str(p) if p.is_file() else ""
    model_dir = Path(model_path).parent
    for pattern in ("*mmproj*.gguf", "*MMPROJ*.gguf"):
        matches = sorted(model_dir.glob(pattern))
        if matches:
            return str(matches[0])
    if config.MODELS_DIR.is_dir():
        matches = sorted(config.MODELS_DIR.rglob("*mmproj*.gguf"))
        if matches:
            return str(matches[0])
    return ""


def _wait_for_health(timeout_s: float) -> bool:
    """Wait until server is genuinely ready (HTTP 200 only; never accepts 503)."""
    ep = parse_endpoint()
    health_path = _join_path(ep.server_root, "/health")
    models_path = _join_path(ep.base_path, "/models")
    deadline = time.monotonic() + max(0.0, timeout_s)
    while time.monotonic() <= deadline:
        with _proc_lock:
            proc = _proc
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        status, _ = _http_get_json(health_path, timeout=config.LLAMA_PROBE_TIMEOUT_S)
        if status == 200:
            return True
        # Non-llama OpenAI-compatible servers may return 404/405 for /health
        if status in (404, 405):
            m_status, _ = _http_get_json(models_path, timeout=config.LLAMA_PROBE_TIMEOUT_S)
            if m_status == 200:
                return True
        time.sleep(max(0.05, config.LLAMA_HEALTH_POLL_INTERVAL_S))
    return False


def start() -> ModelCapabilities:
    """Start managed llama-server (if LLAMA_AUTO_START=1) or verify an external one."""
    global _proc, _active_model, _active_mmproj

    if not config.LLAMA_AUTO_START:
        print(f"⏳ Waiting for LLM server at {config.LLAMA_BASE_URL} (timeout {config.LLAMA_STARTUP_TIMEOUT_S:.0f}s)...")
        if not _wait_for_health(config.LLAMA_STARTUP_TIMEOUT_S):
            raise RuntimeError(
                f"LLM server at {config.LLAMA_BASE_URL} is not reachable/ready after "
                f"{config.LLAMA_STARTUP_TIMEOUT_S:.0f}s."
            )
        _active_model = config.MODEL_PATH
        caps = probe_capabilities(force=True)
        print(
            f"✅ LLM server ready | model={caps.model_label or caps.model_id} "
            f"| vision={caps.supports_vision} audio={caps.supports_audio} "
            f"thinking={caps.supports_thinking} ctx={caps.n_ctx} ({caps.source})"
        )
        return caps

    cmd = server_command()
    check_build(cmd)

    model = config.MODEL_PATH.strip().strip('"')
    if not model or not Path(model).is_file():
        raise RuntimeError(f"Model file not found: {model!r}")
    mmproj = _find_mmproj(model)

    args = [
        "-m", model,
        "--host", config.LLAMA_HOST,
        "--port", str(config.LLAMA_PORT),
        "-c", str(config.LLAMA_CTX_SIZE),
        "-t", str(config.LLAMA_THREADS),
        "--threads-batch", str(config.LLAMA_THREADS_BATCH),
        "-b", str(config.LLAMA_BATCH_SIZE),
        "-ub", str(config.LLAMA_UBATCH_SIZE),
        "--reasoning", "auto",
    ]
    if config.LLAMA_N_GPU_LAYERS:
        args += ["-ngl", config.LLAMA_N_GPU_LAYERS]
    if mmproj:
        args += ["--mmproj", mmproj]
    if config.LLAMA_EXTRA_ARGS:
        args += shlex.split(config.LLAMA_EXTRA_ARGS, posix=(os.name != "nt"))

    print(f"🚀 Starting llama-server: {Path(model).name} (ctx={config.LLAMA_CTX_SIZE}, threads={config.LLAMA_THREADS})...")
    with _proc_lock:
        _proc = subprocess.Popen(
            cmd + args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(config.PROJECT_ROOT),
        )
    if not _wait_for_health(config.LLAMA_STARTUP_TIMEOUT_S):
        stop()
        raise RuntimeError(f"llama-server did not become ready in {config.LLAMA_STARTUP_TIMEOUT_S:.0f}s")

    _active_model = model
    _active_mmproj = mmproj
    caps = probe_capabilities(force=True)
    print(
        f"✅ llama-server ready | model={caps.model_label or caps.model_id} "
        f"| vision={caps.supports_vision} audio={caps.supports_audio} "
        f"thinking={caps.supports_thinking} ctx={caps.n_ctx} ({caps.source})"
    )
    return caps


def stop() -> None:
    global _proc, _active_model, _active_mmproj
    with _proc_lock:
        proc = _proc
        _proc = None
        _active_model = ""
        _active_mmproj = ""
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=max(1.0, config.LLAMA_SHUTDOWN_TIMEOUT_S))
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _parse_override_mode(mode: str, detected: bool, global_enabled: bool) -> bool:
    if not global_enabled:
        return False
    low = (mode or "auto").strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return detected


def _extract_model_id_from_models() -> str:
    ep = parse_endpoint()
    status, data = _http_get_json(_join_path(ep.base_path, "/models"))
    if status != 200 or not data:
        return ""
    items = data.get("data")
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict) and first.get("id"):
            return str(first["id"]).strip()
    return ""


def probe_capabilities(force: bool = False) -> ModelCapabilities:
    """Inspect live server properties without loading router models (autoload=0)."""
    global _cached_caps
    with _caps_lock:
        if _cached_caps is not None and not force:
            return _cached_caps

    ep = parse_endpoint()
    # Query ?autoload=0 so llama-server in router mode does not load an idle model.
    status, props = _http_get_json(_join_path(ep.server_root, "/props?autoload=0"))
    if status != 200 or props is None:
        status, props = _http_get_json(_join_path(ep.server_root, "/props"))

    detected_audio = False
    detected_vision = False
    detected_video = False
    detected_thinking = False
    effort_levels: list[str] = []
    voices: list[str] = []
    n_ctx = config.LLAMA_CTX_SIZE
    build_info = ""
    source = "env_fallback"
    model_id = config.LLAMA_MODEL
    label = config.MODEL_LABEL or (Path(config.MODEL_PATH).stem if config.MODEL_PATH else "")

    if status == 200 and isinstance(props, dict) and props:
        source = "props"
        modalities = props.get("modalities")
        if isinstance(modalities, dict):
            detected_vision = bool(modalities.get("vision", False))
            detected_audio = bool(modalities.get("audio", False))
            detected_video = bool(modalities.get("video", False))
        elif isinstance(modalities, list):
            low_mods = {str(x).lower() for x in modalities}
            detected_vision = "vision" in low_mods or "image" in low_mods
            detected_audio = "audio" in low_mods
            detected_video = "video" in low_mods

        gen_defaults = props.get("default_generation_settings")
        if isinstance(gen_defaults, dict):
            raw_ctx = gen_defaults.get("n_ctx")
            if isinstance(raw_ctx, int) and raw_ctx > 0:
                n_ctx = raw_ctx

        chat_template = str(props.get("chat_template") or "")
        caps_obj = props.get("chat_template_caps")
        if isinstance(caps_obj, dict):
            levels = caps_obj.get("reasoning_effort_levels")
            if isinstance(levels, list) and levels:
                effort_levels = [str(x) for x in levels if x]
                detected_thinking = True
            if caps_obj.get("supports_thinking") is True:
                detected_thinking = True
        if not detected_thinking and chat_template:
            tpl_low = chat_template.lower()
            detected_thinking = any(m.lower() in tpl_low for m in config.REASONING_TEMPLATE_MARKERS)

        raw_voices = props.get("voices")
        if isinstance(raw_voices, list):
            voices = [str(v) for v in raw_voices if v]

        build_info = str(props.get("build_info") or "")
        prop_model = str(props.get("model_path") or props.get("model_alias") or "").strip()
        if prop_model and not label:
            label = Path(prop_model).stem
        if prop_model and (not model_id or model_id == "local-model"):
            model_id = str(props.get("model_alias") or Path(prop_model).stem)
    else:
        listed = _extract_model_id_from_models()
        if listed:
            source = "models"
            if not model_id or model_id == "local-model":
                model_id = listed
            if not label:
                label = listed

    caps = ModelCapabilities(
        backend=config.LLM_BACKEND,
        model_id=model_id,
        model_label=label or model_id,
        supports_vision=_parse_override_mode(
            config.LLAMA_SUPPORTS_VISION_MODE, detected_vision, config.LLAMA_ENABLE_IMAGES
        ),
        supports_audio=_parse_override_mode(
            config.LLAMA_SUPPORTS_AUDIO_MODE, detected_audio, config.LLAMA_ENABLE_AUDIO
        ),
        supports_video=detected_video and config.LLAMA_ENABLE_IMAGES,
        supports_thinking=detected_thinking,
        reasoning_effort_levels=effort_levels,
        n_ctx=n_ctx,
        build_info=build_info,
        voices=voices,
        source=source,
    )
    with _caps_lock:
        _cached_caps = caps
    return caps


def get_capabilities() -> ModelCapabilities:
    with _caps_lock:
        if _cached_caps is not None:
            return _cached_caps
    return probe_capabilities(force=True)


# ── boundary-safe streaming think-tag router ─────────────────────
class StreamingThinkFilter:
    """Split raw SSE content into (visible_delta, reasoning_delta) safely.

    Unlike per-token regexes, this keeps a bounded lookahead tail so tags
    broken across chunks (e.g. "<", "think", ">") are caught cleanly without
    damaging repeated letters or numbers in normal text.
    """

    def __init__(self, max_tag_buffer: int | None = None) -> None:
        self._buf = ""
        self._in_think = False
        self._close_tag = ""
        self._open_pairs = tuple((o.lower(), c.lower(), len(o), len(c)) for o, c in _THINK_TAG_PAIRS)
        longest_marker = max(max(len(o), len(c)) for o, c in _THINK_TAG_PAIRS)
        configured = config.THINK_TAG_BUFFER_MAX_CHARS if max_tag_buffer is None else max_tag_buffer
        self._max_lookahead = max(longest_marker, configured)

    @staticmethod
    def _partial_prefix_len(text_low: str, candidates: tuple[str, ...]) -> int:
        best = 0
        limit = min(len(text_low), max(len(c) for c in candidates) - 1)
        for length in range(1, limit + 1):
            tail = text_low[-length:]
            if any(c.startswith(tail) for c in candidates):
                best = length
        return best

    def feed(self, chunk: str, *, final: bool = False) -> tuple[str, str]:
        if chunk:
            self._buf += chunk
        visible_parts: list[str] = []
        reasoning_parts: list[str] = []

        open_tags = tuple(o for o, _, _, _ in self._open_pairs)

        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                idx = low.find(self._close_tag)
                if idx >= 0:
                    if idx > 0:
                        reasoning_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._close_tag):]
                    self._in_think = False
                    self._close_tag = ""
                    continue
                if final:
                    reasoning_parts.append(self._buf)
                    self._buf = ""
                    break
                keep = self._partial_prefix_len(low, (self._close_tag,))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    reasoning_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

            # Not inside a thinking block: find earliest opening tag
            best_idx = -1
            best_pair: tuple[str, str, int, int] | None = None
            for pair in self._open_pairs:
                idx = low.find(pair[0])
                if idx >= 0 and (best_idx < 0 or idx < best_idx):
                    best_idx = idx
                    best_pair = pair

            if best_pair is not None:
                if best_idx > 0:
                    visible_parts.append(self._buf[:best_idx])
                self._buf = self._buf[best_idx + best_pair[2]:]
                self._in_think = True
                self._close_tag = best_pair[1]
                continue

            if final:
                visible_parts.append(self._buf)
                self._buf = ""
                break

            # Hold back only a short tail if it could still become an opening tag
            keep = self._partial_prefix_len(low, open_tags)
            if keep == 0:
                last_lt = low.rfind("<")
                if last_lt >= 0 and (len(low) - last_lt) <= self._max_lookahead:
                    keep = len(low) - last_lt
            emit_len = len(self._buf) - keep
            if emit_len > 0:
                visible_parts.append(self._buf[:emit_len])
                self._buf = self._buf[emit_len:]
            break

        visible = _ORPHAN_TAG_RE.sub("", "".join(visible_parts))
        reasoning = "".join(reasoning_parts)
        return visible, reasoning

    def flush(self) -> tuple[str, str]:
        return self.feed("", final=True)


def strip_control_tags(text: str) -> str:
    """Remove stray thinking/control markup from final stored text."""
    if not text:
        return ""
    filt = StreamingThinkFilter()
    vis, _ = filt.feed(text, final=True)
    return _ORPHAN_TAG_RE.sub("", vis).strip()


# ── request builder ──────────────────────────────────────────────
def build_chat_body(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 0,
    stream: bool = True,
    temperature: float | None = None,
    sampler: dict[str, Any] | None = None,
    json_schema: dict[str, Any] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible /v1/chat/completions payload."""
    s = sampler or {}
    think_on = config.REASONING_DEFAULT_ENABLED if enable_thinking is None else bool(enable_thinking)
    caps = get_capabilities()
    effective_model = model_id or caps.model_id or config.LLAMA_MODEL

    body: dict[str, Any] = {
        "model": effective_model,
        "messages": messages,
        "stream": stream,
        "cache_prompt": True,
        "temperature": temperature if temperature is not None else s.get("temperature", config.DEFAULT_SAMPLER["temperature"]),
    }

    resolved_max = max_tokens if max_tokens > 0 else int(s.get("max_output_tokens") or 0)
    if resolved_max > 0:
        body["max_tokens"] = resolved_max

    mirostat_on = int(s.get("mirostat") or 0) > 0
    for key in config.OPTIONAL_SAMPLER_KEYS:
        if key not in s or s[key] is None:
            continue
        if key in _MIROSTAT_EXTRA_KEYS and not mirostat_on:
            continue
        val = s[key]
        if key in _POSITIVE_ONLY_SAMPLER_KEYS:
            if float(val) <= 0:
                continue
        body[key] = val

    seed = int(s.get("seed") or 0)
    if seed > 0:
        body["seed"] = seed

    # Per-request thinking control (requires llama-server started with --reasoning auto)
    fmt = config.REASONING_FORMAT_ON if think_on else config.REASONING_FORMAT_OFF
    if fmt:
        body["reasoning_format"] = fmt
    if config.REASONING_SEND_TEMPLATE_KWARGS:
        kwargs: dict[str, Any] = {"enable_thinking": think_on}
        if think_on and reasoning_effort and (
            not caps.reasoning_effort_levels or reasoning_effort in caps.reasoning_effort_levels
        ):
            kwargs["reasoning_effort"] = reasoning_effort
        body["chat_template_kwargs"] = kwargs
    if config.REASONING_SEND_BUDGET_TOKENS:
        body["thinking_budget_tokens"] = config.THINKING_BUDGET_ON if think_on else config.THINKING_BUDGET_OFF
    if think_on and reasoning_effort and (
        not caps.reasoning_effort_levels or reasoning_effort in caps.reasoning_effort_levels
    ):
        body["reasoning_effort"] = reasoning_effort

    if json_schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"schema": json_schema},
        }
    if stream:
        body["stream_options"] = {"include_usage": True}

    return body


def chat_blocking(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1,
    temperature: float | None = None,
    sampler: dict[str, Any] | None = None,
    json_schema: dict[str, Any] | None = None,
    enable_thinking: bool = False,
    timeout_s: float | None = None,
) -> str:
    """Non-streaming request (used for cache priming and structured calls)."""
    ep = parse_endpoint()
    path = _join_path(ep.base_path, "/chat/completions")
    body = build_chat_body(
        messages,
        max_tokens=max_tokens,
        stream=False,
        temperature=temperature,
        sampler=sampler,
        json_schema=json_schema,
        enable_thinking=enable_thinking,
    )
    conn = _connect(timeout_s or config.LLAMA_REQUEST_TIMEOUT_S, ep)
    try:
        conn.request("POST", path, json.dumps(body, ensure_ascii=False).encode("utf-8"), _auth_headers(include_json=True))
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"LLM HTTP {resp.status}: {raw[:config.HTTP_ERROR_PREVIEW_BYTES]!r}")
        data = json.loads(raw.decode("utf-8", errors="replace") or "{}")
    finally:
        try:
            conn.close()
        except OSError:
            pass
    if "error" in data:
        raise RuntimeError(f"LLM error: {data['error']}")
    choices = data.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("message") or {}).get("content") or ""
    return strip_control_tags(content) if not enable_thinking else content


class ChatStream:
    """SSE chat stream with real socket-level cancel() and separated reasoning."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.conn: http.client.HTTPConnection | None = None
        self.cancelled = False
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.finish_reason: str | None = None
        self._lock = threading.Lock()

    def run(
        self,
        on_delta: Callable[[str], None],
        on_reasoning: Callable[[str], None] | None = None,
    ) -> None:
        ep = parse_endpoint()
        path = _join_path(ep.base_path, "/chat/completions")
        conn = _connect(config.LLAMA_REQUEST_TIMEOUT_S, ep)
        with self._lock:
            if self.cancelled:
                try:
                    conn.close()
                except OSError:
                    pass
                return
            self.conn = conn

        think_filter = StreamingThinkFilter()
        try:
            payload_bytes = json.dumps(self.body, ensure_ascii=False).encode("utf-8")
            conn.request("POST", path, payload_bytes, _auth_headers(include_json=True))
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read()[:config.HTTP_ERROR_PREVIEW_BYTES]
                raise RuntimeError(f"LLM HTTP {resp.status}: {err_body!r}")

            while not self.cancelled:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    pt = usage.get("prompt_tokens")
                    ct = usage.get("completion_tokens")
                    if isinstance(pt, int):
                        self.prompt_tokens = pt
                    if isinstance(ct, int):
                        self.completion_tokens = ct

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                if choice.get("finish_reason"):
                    self.finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue

                reason_raw = delta.get("reasoning_content") or delta.get("reasoning")
                if reason_raw and on_reasoning:
                    on_reasoning(str(reason_raw))

                content_raw = delta.get("content")
                if content_raw:
                    vis, embedded_reason = think_filter.feed(str(content_raw), final=False)
                    if embedded_reason and on_reasoning:
                        on_reasoning(embedded_reason)
                    if vis:
                        on_delta(vis)

            if not self.cancelled:
                vis_tail, reason_tail = think_filter.flush()
                if reason_tail and on_reasoning:
                    on_reasoning(reason_tail)
                if vis_tail:
                    on_delta(vis_tail)
        except Exception as exc:
            if not self.cancelled:
                raise RuntimeError(f"LLM stream interrupted: {type(exc).__name__}: {exc}") from exc
        finally:
            with self._lock:
                c = self.conn
                self.conn = None
            if c is not None:
                try:
                    c.close()
                except OSError:
                    pass

    def cancel(self) -> None:
        """Abort generation server-side immediately. Safe from any thread."""
        with self._lock:
            self.cancelled = True
            conn = self.conn
        if conn is None:
            return
        try:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            conn.close()
        except OSError:
            pass


def prime_cache(messages: list[dict[str, Any]]) -> None:
    """Best-effort KV-cache warmup while user is still speaking."""
    if not config.LLAMA_ENABLE_CACHE_PRIME or not messages:
        return
    t0 = time.monotonic()
    try:
        chat_blocking(
            messages,
            max_tokens=1,
            enable_thinking=False,
            timeout_s=config.LLAMA_CACHE_PRIME_TIMEOUT_S,
        )
        print(f"⚡ Primed KV cache ({time.monotonic() - t0:.2f}s)")
    except Exception as exc:
        print(f"⚡ Cache priming skipped: {exc}")
