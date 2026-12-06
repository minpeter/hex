#!/usr/bin/env python3
"""Persistent OpenVINO GenAI ASR worker for Hex.

Protocol over stdin / stdout (newline-delimited JSON + optional raw LE f32 PCM):
  Request header line (UTF-8 JSON + '\\n'):
    - {"op": "load", "model_dir": "...", "device": "GPU",
       "kv_cache_precision": "f16", "cache_dir": "..."}
    - {"op": "transcribe", "n_samples": N, "language": "Korean"|null,
       "context": "..."|null, "max_new_tokens": 300, "warmup": false}
      followed immediately by N * 4 raw little-endian float32 PCM bytes (16 kHz mono).
    - {"op": "health"}
    - {"op": "unload"}
    - {"op": "shutdown"}

  Response line (UTF-8 JSON + '\\n'):
    - {"ok": true, ...}
    - {"ok": false, "error": "..."}
"""

import array
import gc
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

# Redirect fd 1 -> fd 2 BEFORE importing OpenVINO so stray C++/driver prints
# never corrupt the JSON protocol channel.
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_NONE_SENTINELS = frozenset({"0", "none", "off", "false", "no"})


def _send(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _read_exact(stream, n_bytes: int) -> bytes:
    if n_bytes == 0:
        return b""
    buf = bytearray(n_bytes)
    view = memoryview(buf)
    read_total = 0
    while read_total < n_bytes:
        chunk = stream.read(n_bytes - read_total)
        if not chunk:
            raise EOFError(
                f"unexpected EOF reading audio payload ({read_total}/{n_bytes} bytes)"
            )
        end = read_total + len(chunk)
        view[read_total:end] = chunk
        read_total = end
    return bytes(buf)


def _read_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split(":", 1)[1].strip().split()[0])
                return round(kb / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def _detect_genai_lib() -> tuple[str, bool]:
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            if "libopenvino_genai.so" in line and "/" in line:
                lib_path = line.split()[-1]
                patched = "site-packages/openvino_genai" not in lib_path
                return lib_path, patched
    except Exception:
        pass
    return "", False


def _detect_gpu_plugin_sha8() -> str:
    try:
        import hashlib
        for line in Path("/proc/self/maps").read_text().splitlines():
            if line.endswith("/libopenvino_intel_gpu_plugin.so") and "/" in line:
                lib_path = line.split()[-1]
                return hashlib.sha256(Path(lib_path).read_bytes()).hexdigest()[:8]
    except Exception:
        pass
    return ""


def _worker_dir() -> Path:
    file_path = globals().get("__file__")
    if file_path:
        return Path(file_path).resolve().parent
    return Path.home() / ".local" / "share" / "hex" / "openvino"


def _resolve_spec_config() -> tuple[bool, str, int]:
    enabled_raw = os.environ.get("HEX_OV_SPEC", "").strip().lower()
    draft_env = os.environ.get("HEX_OV_SPEC_DRAFT", "").strip()
    default_draft = str(_worker_dir() / "draft" / "jamo_ctc_head_v4.pt")
    draft_path = draft_env or default_draft
    spec_k = int(os.environ.get("HEX_OV_SPEC_K", "6") or "6")
    enabled = enabled_raw in ("1", "true", "yes", "on") or bool(draft_env)
    if enabled and not Path(draft_path).is_file():
        sys.stderr.write(
            f"[hex-ov] HEX_OV_SPEC requested but draft checkpoint missing: {draft_path}; "
            "using standard pipeline\n"
        )
        return False, "", spec_k
    return enabled, (draft_path if enabled else ""), max(2, min(6, spec_k))


def _resolve_perf_hints(device: str, req: dict) -> tuple[str | None, str | None]:
    is_gpu = device.upper().startswith("GPU")

    hint_raw = req.get("performance_hint")
    if hint_raw is None:
        hint_raw = os.environ.get("HEX_OPENVINO_PERFORMANCE_HINT")
    if hint_raw is None:
        perf_hint = "LATENCY" if is_gpu else None
    else:
        val = str(hint_raw).strip()
        perf_hint = None if (not val or val.lower() in _NONE_SENTINELS) else val

    streams_raw = req.get("num_streams")
    if streams_raw is None:
        streams_raw = os.environ.get("HEX_OPENVINO_NUM_STREAMS")
    if streams_raw is None:
        num_streams = "1" if is_gpu else None
    else:
        val = str(streams_raw).strip()
        num_streams = None if (not val or val.lower() in _NONE_SENTINELS) else val

    return perf_hint, num_streams


def _vad_gate_enabled() -> bool:
    raw = os.environ.get("HEX_OV_VAD_GATE", "1").strip().lower()
    return raw not in _NONE_SENTINELS


def _should_skip_silent_audio(raw_audio: bytes, n_samples: int) -> tuple[bool, str]:
    """Conservative defense-in-depth energy/stationarity gate for 16 kHz f32 PCM.

    Hex's primary VAD is Silero VAD v6.2 in Rust (`holds_no_speech`). This secondary
    gate prevents prompt-echo/room-tone hallucinations if the worker is called directly
    or when Silero VAD is unavailable, while keeping a wide margin for quiet whispers
    (calibrated across 91 Korean speech clips + -22 dB whisper fixtures).
    """
    if n_samples == 0:
        return True, "empty"
    if not _vad_gate_enabled():
        return False, ""

    frame_len = 480  # 30 ms at 16 kHz
    try:
        import numpy as np

        wav = np.frombuffer(raw_audio, dtype="<f4")
        if wav.size == 0:
            return True, "empty"
        peak = float(np.max(np.abs(wav)))
        if peak < 0.005:
            return True, "low_energy"

        n_frames = wav.size // frame_len
        if n_frames >= 1:
            frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
            frms = np.sqrt(np.mean(frames * frames, axis=1))
            max_frame_rms = float(np.max(frms))
            if max_frame_rms < 0.0025:
                return True, "low_energy"
            if n_frames >= 20:
                p95 = float(np.percentile(frms, 95))
                p20 = float(np.percentile(frms, 20))
                if (p95 / max(p20, 1e-6)) < 1.35 and max_frame_rms < 0.05:
                    return True, "stationary_noise"
        else:
            rms = float(np.sqrt(np.mean(wav * wav)))
            if rms < 0.0025:
                return True, "low_energy"
        return False, ""
    except Exception:
        arr = array.array("f")
        arr.frombytes(raw_audio)
        if sys.byteorder != "little":
            arr.byteswap()
        if not arr:
            return True, "empty"
        peak = max(abs(x) for x in arr)
        if peak < 0.005:
            return True, "low_energy"
        rms = math.sqrt(sum(x * x for x in arr) / len(arr))
        if rms < 0.001:
            return True, "low_energy"
        return False, ""


def _bytes_to_f32_list(raw: bytes) -> list[float]:
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


SINO_DIGIT = {"영": 0, "공": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5,
              "육": 6, "칠": 7, "팔": 8, "구": 9}
SINO_PLACE = {"십": 10, "백": 100, "천": 1000}
SINO_BIG = {"만": 10**4, "억": 10**8, "조": 10**12}
NATIVE = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4,
          "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
          "스물": 20, "서른": 30, "마흔": 40, "쉰": 50, "예순": 60,
          "일흔": 70, "여든": 80, "아흔": 90}
UNITS = ["퍼센트", "만원", "억원", "시간", "그릇", "년", "월", "일", "시", "분",
         "초", "개", "명", "원", "대", "사", "살", "층", "호", "%"]
UNITS.sort(key=len, reverse=True)
TOK = re.compile(r"\S+")


def parse_sino(tokens):
    total = 0
    section = 0
    current = None
    for t in tokens:
        if t in SINO_DIGIT:
            if current is not None and current >= 0:
                # consecutive digit words: only meaningful in decimal/phone-like runs
                current = current * 10 + SINO_DIGIT[t]
            else:
                current = SINO_DIGIT[t]
        elif t in SINO_PLACE:
            section += (current if current is not None else 1) * SINO_PLACE[t]
            current = None
        elif t in SINO_BIG:
            section += current if current is not None else 0
            total += section * SINO_BIG[t]
            section = 0
            current = None
        else:
            return None
    return total + section + (current or 0)


def parse_native(tokens):
    if not all(t in NATIVE for t in tokens):
        return None
    value = 0
    for t in tokens:
        value += NATIVE[t]
    return value


def parse_number(tokens):
    if not tokens:
        return None
    if any(t in NATIVE for t in tokens):
        return parse_native(tokens)
    return parse_sino(tokens)


def format_value(v):
    return str(int(v))


def split_range(tokens):
    """Split e.g. ['십','칠','십','팔'] into two parseable numbers (17, 18)."""
    candidates = []
    for i in range(1, len(tokens)):
        a, b = parse_number(tokens[:i]), parse_number(tokens[i:])
        if a is not None and b is not None and a > 0 and b > 0:
            candidates.append((a, b))
    if not candidates:
        return None
    # Prefer the tightest pair (17/18 rather than 10/78).
    return min(candidates, key=lambda ab: abs(ab[0] - ab[1]))


PARTICLES = ["은", "는", "이", "가", "을", "를", "에", "에게", "에서", "에도", "에는",
             "도", "만", "의", "과", "와", "로", "으로", "부터", "까지", "씩", "쯤",
             "째", "이었", "였", "입니", "입니다", "이다", "이고", "이면", "이라고",
             "라고", "라는", "월"]


def rest_is_grammatical(rest):
    return rest == "" or any(rest.startswith(p) for p in PARTICLES)


def unit_at(token):
    for u in UNITS:
        if token.startswith(u):
            return u, token[len(u):]
    return None, None


SINO_ALL = set(SINO_DIGIT) | set(SINO_PLACE) | set(SINO_BIG)


def expand_token(tok):
    if tok in NATIVE:
        return [tok]
    # Only split joined Sino numerals that contain a place/big-unit char and parse
    # cleanly (이백, 삼십, 십칠, 이천). Ambiguous words like 일이/사이/만한 stay intact.
    if (len(tok) > 1 and all(c in SINO_ALL for c in tok)
            and any(c in SINO_PLACE or c in SINO_BIG for c in tok)):
        parts = list(tok)
        if parse_sino(parts) is not None:
            return parts
    return [tok]


def normalize_text(text):
    raw = [m.group() for m in TOK.finditer(text)]
    toks = []
    for t in raw:
        for part in expand_token(t):
            toks.append((part, 0, 0))
    out = []
    i = 0
    while i < len(toks):
        tok = toks[i][0]
        # "오전짜리" -> 5전짜리 (special: 오전 is 5 jeon here, not AM)
        if tok == "오전짜리":
            out.append("5전짜리"); i += 1; continue
        # decimal: number words + 점/쩜 + digit words
        if tok in SINO_ALL or tok in NATIVE:
            j = i
            run = []
            while j < len(toks) and toks[j][0] in set(SINO_DIGIT) | set(SINO_PLACE) | set(SINO_BIG) | set(NATIVE):
                run.append(toks[j][0]); j += 1
            # decimal?
            if j < len(toks) and toks[j][0] in ("점", "쩜"):
                k = j + 1
                frac = []
                while k < len(toks) and toks[k][0] in SINO_DIGIT:
                    frac.append(str(SINO_DIGIT[toks[k][0]])); k += 1
                if run and frac:
                    left = parse_number(run)
                    if left is not None:
                        value = f"{format_value(left)}.{''.join(frac)}"
                        # keep the unit attached: 5.94시간
                        if k < len(toks):
                            u, rest = unit_at(toks[k][0])
                            if u and rest_is_grammatical(rest):
                                value += u + rest
                                k += 1
                        out.append(value)
                        i = k; continue
            # number + unit
            if j < len(toks):
                u, rest = unit_at(toks[j][0])
                if u and rest_is_grammatical(rest):
                    # range: two numbers before 대
                    if u == "대" and len(run) >= 4:
                        r = split_range(run)
                        if r:
                            out.append(f"{format_value(r[0])} {format_value(r[1])}대{rest}")
                            i = j + 1; continue
                    value = parse_number(run)
                    if value is not None and value > 0:
                        if u == "퍼센트":
                            u = "%"
                        # keep big unit formatting: 이백 만 명 -> 200만명
                        big = None
                        for t in reversed(run):
                            if t in SINO_BIG:
                                big = t; break
                        if big and u not in ("만원", "억원"):
                            scaled = value // SINO_BIG[big]
                            out.append(f"{format_value(scaled)}{big}{u}{rest}")
                        else:
                            out.append(f"{format_value(value)}{u}{rest}")
                        i = j + 1; continue
        out.append(tok)
        i += 1
    # reconstruct with single spaces (input is already space-separated)
    return " ".join(out)


def main() -> int:
    try:
        import openvino as ov
        import openvino_genai as ov_genai
    except Exception as exc:
        _send({"ok": False, "error": f"failed to import openvino_genai: {exc}"})
        return 1

    core = ov.Core()
    ov_version = ov.get_version()
    genai_version = getattr(ov_genai, "__version__", "unknown")
    genai_lib_path, patched_genai = _detect_genai_lib()
    spec_enabled, spec_draft_path, spec_k = _resolve_spec_config()

    pipe = None
    spec_engine = None
    loaded_model_dir = None
    loaded_device = None
    gpu_plugin_sha8 = ""
    stdin_buf = sys.stdin.buffer

    while True:
        raw_line = stdin_buf.readline()
        if not raw_line:
            # Parent closed stdin (normal drop or crash) -> clean exit.
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except Exception as exc:
            _send({"ok": False, "error": f"invalid JSON request: {exc}"})
            continue

        op = req.get("op")

        if op == "load":
            model_dir = str(req.get("model_dir") or "")
            device = str(req.get("device") or "GPU")
            kv_prec = req.get("kv_cache_precision")
            cache_dir = req.get("cache_dir")

            if not model_dir:
                _send({"ok": False, "error": "load requires non-empty model_dir"})
                continue

            # Release any previous pipeline before loading the new one.
            pipe = None
            spec_engine = None
            loaded_model_dir = None
            loaded_device = None
            gc.collect()

            props = {}
            if kv_prec:
                props["KV_CACHE_PRECISION"] = str(kv_prec)
            perf_hint, num_streams = _resolve_perf_hints(device, req)
            if perf_hint:
                props["PERFORMANCE_HINT"] = perf_hint
            if num_streams:
                props["NUM_STREAMS"] = num_streams
            if cache_dir:
                try:
                    Path(cache_dir).mkdir(parents=True, exist_ok=True)
                    props["CACHE_DIR"] = str(cache_dir)
                except Exception as exc:
                    sys.stderr.write(f"[hex-ov] warning: could not prepare cache_dir {cache_dir}: {exc}\n")

            try:
                device_name = str(core.get_property(device, "FULL_DEVICE_NAME"))
            except Exception:
                device_name = device

            # Re-evaluate speculative config at load time so env/checkpoint checks stay fresh.
            spec_enabled, spec_draft_path, spec_k = _resolve_spec_config()

            t0 = time.perf_counter()
            try:
                if spec_enabled:
                    wdir = str(_worker_dir())
                    if wdir not in sys.path:
                        sys.path.insert(0, wdir)
                    try:
                        from spec_engine import SpeculativeQwen3ASREngine
                    except ImportError:
                        from openvino_spec_engine import SpeculativeQwen3ASREngine
                    spec_engine = SpeculativeQwen3ASREngine(
                        model_dir=model_dir,
                        draft_path=spec_draft_path,
                        device=device,
                        kv_prec=str(kv_prec or "f16"),
                        cache_dir=str(cache_dir) if cache_dir else None,
                        spec_k=spec_k,
                    )
                else:
                    pipe = ov_genai.ASRPipeline(model_dir, device, **props)
                load_ms = (time.perf_counter() - t0) * 1000.0
                loaded_model_dir = model_dir
                loaded_device = device
                gpu_plugin_sha8 = _detect_gpu_plugin_sha8()
                _send({
                    "ok": True,
                    "device": device,
                    "device_name": device_name,
                    "ov_version": ov_version,
                    "genai_version": genai_version,
                    "genai_lib_path": genai_lib_path,
                    "patched_genai": patched_genai,
                    "gpu_plugin_sha": gpu_plugin_sha8,
                    "performance_hint": perf_hint or "",
                    "num_streams": num_streams or "",
                    "speculative": spec_engine is not None,
                    "spec_draft": spec_draft_path if spec_engine is not None else "",
                    "spec_k": spec_k if spec_engine is not None else 1,
                    "load_ms": round(load_ms, 2),
                    "rss_mb": _read_rss_mb(),
                })
            except Exception as exc:
                pipe = None
                spec_engine = None
                sys.stderr.write(traceback.format_exc())
                _send({"ok": False, "error": f"ASRPipeline load failed ({device}): {exc}"})

        elif op == "transcribe":
            n_samples = int(req.get("n_samples") or 0)
            if n_samples < 0:
                _send({"ok": False, "error": f"invalid n_samples: {n_samples}"})
                continue

            try:
                raw_audio = _read_exact(stdin_buf, n_samples * 4)
            except EOFError as exc:
                _send({"ok": False, "error": str(exc)})
                break

            if pipe is None and spec_engine is None:
                _send({"ok": False, "error": "no OpenVINO pipeline is loaded"})
                continue

            if n_samples == 0:
                _send({
                    "ok": True,
                    "text": "",
                    "infer_ms": 0.0,
                    "tokens": 0,
                    "rss_mb": _read_rss_mb(),
                })
                continue

            is_warmup = bool(req.get("warmup"))
            if not is_warmup:
                skip, reason = _should_skip_silent_audio(raw_audio, n_samples)
                if skip:
                    _send({
                        "ok": True,
                        "text": "",
                        "infer_ms": 0.0,
                        "tokens": 0,
                        "vad_skipped": True,
                        "vad_reason": reason,
                        "rss_mb": _read_rss_mb(),
                    })
                    continue

            language = req.get("language")
            context = req.get("context")
            max_new_tokens = int(req.get("max_new_tokens") or 300)

            try:
                # Scale the generation cap with audio length: the fixed 300-token cap
                # truncates recordings longer than ~50 s (81 s needs ~493 tokens).
                duration_s = n_samples / 16000.0
                scaled_max_tokens = (
                    max_new_tokens
                    if is_warmup
                    else max(max_new_tokens, min(2048, int(duration_s * 10) + 64))
                )

                if spec_engine is not None:
                    import numpy as np
                    wav = np.frombuffer(raw_audio, dtype="<f4").copy()
                    t0 = time.perf_counter()
                    # Chunk audio longer than 28s cleanly for Qwen3-ASR audio encoder window
                    max_chunk = 28 * 16000
                    if len(wav) <= max_chunk:
                        text, tokens, _stats = spec_engine.transcribe(
                            wav,
                            language=str(language) if language else None,
                            context=str(context) if context else None,
                            max_new_tokens=scaled_max_tokens,
                        )
                    else:
                        parts, tokens = [], 0
                        for off in range(0, len(wav), max_chunk):
                            seg = wav[off : off + max_chunk]
                            if len(seg) < 400:
                                continue
                            t_seg, n_seg, _ = spec_engine.transcribe(
                                seg,
                                language=str(language) if language else None,
                                context=str(context) if context else None,
                                max_new_tokens=max(
                                    max_new_tokens,
                                    min(512, int(len(seg) / 16000.0 * 10) + 64),
                                ),
                            )
                            if t_seg:
                                parts.append(t_seg)
                            tokens += n_seg
                        text = " ".join(parts).strip()
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                else:
                    samples = _bytes_to_f32_list(raw_audio)
                    cfg = pipe.get_generation_config()
                    cfg.language = str(language) if language else None
                    cfg.context = str(context) if context else None
                    cfg.max_new_tokens = scaled_max_tokens

                    t0 = time.perf_counter()
                    res = pipe.generate(samples, cfg)
                    infer_ms = (time.perf_counter() - t0) * 1000.0

                    texts = getattr(res, "texts", None)
                    text = (texts[0] if texts else "").strip()
                    tokens = 0
                    try:
                        pm = getattr(res, "perf_metrics", None)
                        if pm is not None:
                            tokens = int(pm.get_num_generated_tokens())
                    except Exception:
                        tokens = 0

                try:
                    text = normalize_text(text)
                except Exception:
                    pass

                _send({
                    "ok": True,
                    "text": text,
                    "infer_ms": round(infer_ms, 2),
                    "tokens": tokens,
                    "rss_mb": _read_rss_mb(),
                })
            except Exception as exc:
                sys.stderr.write(traceback.format_exc())
                _send({"ok": False, "error": f"OpenVINO transcribe failed: {exc}"})

        elif op == "health":
            _send({
                "ok": True,
                "loaded": (pipe is not None or spec_engine is not None),
                "model_dir": loaded_model_dir,
                "device": loaded_device,
                "patched_genai": patched_genai,
                "gpu_plugin_sha": gpu_plugin_sha8,
                "speculative": spec_engine is not None,
                "spec_draft": spec_draft_path if spec_engine is not None else "",
                "spec_k": spec_k if spec_engine is not None else 1,
                "rss_mb": _read_rss_mb(),
            })

        elif op == "unload":
            pipe = None
            spec_engine = None
            loaded_model_dir = None
            loaded_device = None
            gc.collect()
            _send({"ok": True, "rss_mb": _read_rss_mb()})

        elif op == "shutdown":
            pipe = None
            spec_engine = None
            loaded_model_dir = None
            loaded_device = None
            gc.collect()
            _send({"ok": True})
            break

        else:
            _send({"ok": False, "error": f"unknown op: {op!r}"})

    pipe = None
    spec_engine = None
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
