#!/usr/bin/env python3
"""Self-contained Speculative Qwen3-ASR Engine (stage_gemv_mt B=6 + compact_32k + Jamo-CTC) for Hex.

Opt-in from worker.py when HEX_OV_SPEC=1 (or HEX_OV_SPEC_DRAFT points to a Jamo-CTC checkpoint).
Automatically infers JamoCTCHead architecture (hidden, up, dilations, FFN) from the checkpoint.
"""
import difflib
import time
import os
import unicodedata
from pathlib import Path
import numpy as np
import openvino as ov
import torch
import torch.nn as nn
from transformers import AutoTokenizer, WhisperFeatureExtractor

CHOSEONG = [chr(c) for c in range(0x1100, 0x1113)]   # 1..19
JUNGSEONG = [chr(c) for c in range(0x1161, 0x1176)]  # 20..40
JONGSEONG = [chr(c) for c in range(0x11A8, 0x11C3)]  # 41..67
EXTRA = list(" 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,?!%-")
DEFAULT_VOCAB = ["<blank>"] + CHOSEONG + JUNGSEONG + JONGSEONG + EXTRA
_NONE_SENTINELS = {"", "none", "default", "auto", "-"}


def _resolve_perf_hints(device: str) -> tuple[str | None, str | None]:
    """Resolve OpenVINO performance properties with GPU-friendly defaults."""
    is_gpu = device.upper().startswith("GPU")

    hint_raw = os.environ.get("HEX_OPENVINO_PERFORMANCE_HINT")
    if hint_raw is None:
        perf_hint = "LATENCY" if is_gpu else None
    else:
        value = hint_raw.strip()
        perf_hint = None if value.lower() in _NONE_SENTINELS else value

    streams_raw = os.environ.get("HEX_OPENVINO_NUM_STREAMS")
    if streams_raw is None:
        num_streams = "1" if is_gpu else None
    else:
        value = streams_raw.strip()
        num_streams = None if value.lower() in _NONE_SENTINELS else value

    return perf_hint, num_streams


def _build_fsm_masks(vocab: list[str]):
    l_set = set(CHOSEONG)
    v_set = set(JUNGSEONG)
    t_set = set(JONGSEONG)
    n = len(vocab)
    m0 = np.zeros(n, dtype=np.bool_)
    m1 = np.zeros(n, dtype=np.bool_)
    m2 = np.zeros(n, dtype=np.bool_)
    m0[0] = m1[0] = m2[0] = True
    l_ids, v_ids = set(), set()
    for i, c in enumerate(vocab):
        if i == 0:
            continue
        if c in l_set:
            m0[i] = True
            m2[i] = True
            l_ids.add(i)
        elif c in v_set:
            m1[i] = True
            v_ids.add(i)
        elif c in t_set:
            m2[i] = True
        else:
            m0[i] = True
            m2[i] = True
    return m0, m1, m2, l_ids, v_ids


class JamoCTCHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=256, up=3, vocab_size=len(DEFAULT_VOCAB), dilations=(1, 2, 4, 2), ffn_mult=2):
        super().__init__()
        self.up = up
        self.hidden = hidden
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(in_dim, up * hidden)
        blocks = []
        for d in dilations:
            if ffn_mult > 1:
                blocks.append(nn.Sequential(
                    nn.Conv1d(hidden, hidden, kernel_size=5, padding=2 * d, dilation=d, groups=hidden),
                    nn.Conv1d(hidden, hidden * ffn_mult, kernel_size=1),
                    nn.GELU(),
                    nn.Dropout(0.0),
                    nn.Conv1d(hidden * ffn_mult, hidden, kernel_size=1),
                    nn.Dropout(0.0),
                ))
            else:
                blocks.append(nn.Sequential(
                    nn.Conv1d(hidden, hidden, kernel_size=5, padding=2 * d, dilation=d, groups=hidden),
                    nn.Conv1d(hidden, hidden, kernel_size=1),
                    nn.GELU(),
                    nn.Dropout(0.0),
                ))
        self.conv_blocks = nn.ModuleList(blocks)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in dilations])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.proj(self.in_norm(x)).view(B, T * self.up, self.hidden)
        for blk, ln in zip(self.conv_blocks, self.norms):
            h = h + blk(ln(h).transpose(1, 2)).transpose(1, 2)
        return self.head(self.out_norm(h))


def load_jamo_ctc_checkpoint(path: str | Path) -> tuple[JamoCTCHead, list[str]]:
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
        vocab = list(raw.get("vocab") or DEFAULT_VOCAB)
        up = int(raw.get("up", 3))
        hidden = int(raw.get("hidden", sd["head.weight"].shape[1]))
    else:
        sd = raw
        vocab = list(DEFAULT_VOCAB)
        hidden = int(sd["head.weight"].shape[1])
        up = int(sd["proj.weight"].shape[0] // hidden)

    in_dim = int(sd["proj.weight"].shape[1])
    vocab_size = int(sd["head.weight"].shape[0])
    # Count conv blocks and detect ffn_mult
    blk_idxs = sorted({int(k.split(".")[1]) for k in sd if k.startswith("conv_blocks.")})
    n_blocks = len(blk_idxs)
    ffn_mult = 2 if f"conv_blocks.0.4.weight" in sd else 1
    if isinstance(raw, dict) and "dilations" in raw:
        dilations = tuple(raw["dilations"])
    elif n_blocks == 4:
        dilations = (1, 2, 4, 2)
    elif n_blocks == 2:
        dilations = (1, 2)
    else:
        dilations = tuple(2 ** min(i, 2) for i in range(n_blocks))

    model = JamoCTCHead(
        in_dim=in_dim,
        hidden=hidden,
        up=up,
        vocab_size=vocab_size,
        dilations=dilations,
        ffn_mult=ffn_mult,
    )
    model.load_state_dict(sd)
    model.eval()
    return model, vocab


def get_feat_extract_output_length(n_frames: int) -> int:
    L = n_frames
    for _ in range(3):
        L = (L + 1) // 2
    return L


class SpeculativeQwen3ASREngine:
    EOS_IDS = (151643, 151645)

    def __init__(
        self,
        model_dir: str | Path,
        draft_path: str | Path,
        device: str = "GPU",
        kv_prec: str = "f16",
        cache_dir: str | None = None,
        spec_k: int = 6,
    ):
        self.model_dir = Path(model_dir)
        self.draft_path = Path(draft_path)
        self.spec_k = max(2, min(6, int(spec_k)))

        self.fe = WhisperFeatureExtractor.from_pretrained(str(self.model_dir))
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))

        # Load Jamo-CTC draft head
        self.ctc_model, self.ctc_vocab = load_jamo_ctc_checkpoint(self.draft_path)
        self._m0, self._m1, self._m2, self._l_ids, self._v_ids = _build_fsm_masks(self.ctc_vocab)

        core = ov.Core()
        perf_hint, num_streams = _resolve_perf_hints(device)
        enc_props = {}
        lm_props = {"KV_CACHE_PRECISION": kv_prec}
        if perf_hint:
            enc_props["PERFORMANCE_HINT"] = perf_hint
            lm_props["PERFORMANCE_HINT"] = perf_hint
        if num_streams:
            enc_props["NUM_STREAMS"] = num_streams
            lm_props["NUM_STREAMS"] = num_streams
        if cache_dir:
            enc_props["CACHE_DIR"] = str(cache_dir)
            lm_props["CACHE_DIR"] = str(cache_dir)

        m_enc = core.read_model(str(self.model_dir / "openvino_audio_encoder_model.xml"))
        self.enc_req = core.compile_model(m_enc, device, enc_props).create_infer_request()

        m_emb = core.read_model(str(self.model_dir / "openvino_text_embeddings_model.xml"))
        self.emb_req = core.compile_model(m_emb, "CPU").create_infer_request()

        # Strip trailing Gather(32k->151k) for compact_32k logits (saves ~1.4 ms at B=6)
        m_lm = core.read_model(str(self.model_dir / "openvino_language_model.xml"))
        self.compact_ids = None
        res_op = m_lm.get_results()[0]
        out_node = res_op.input_value(0).get_node()
        if out_node.get_type_name() == "Gather":
            inv_map = out_node.input_value(1).get_node().data
            sentinel = int(inv_map.max())
            kept = np.full(sentinel + 1, 0, dtype=np.int64)
            valid = inv_map < sentinel
            kept[inv_map[valid]] = np.nonzero(valid)[0]
            add_node = out_node.input_value(0).get_node()
            self.compact_ids = kept
            res_op.input(0).replace_source_output(add_node.output(0))
            m_lm.validate_nodes_and_infer_types()

        # Slice the language-model logits to the requested sequence range. The
        # graph input lets prefill request only the last token while verification
        # requests the full speculative batch.
        lm_head_start = ov.opset13.parameter([1], ov.Type.i64, "lm_head_start")
        lm_head_stop = ov.opset13.constant(np.array([1_000_000], dtype=np.int64))
        lm_head_step = ov.opset13.constant(np.array([1], dtype=np.int64))
        lm_head_axis = ov.opset13.constant(np.array([1], dtype=np.int64))
        lm_logits = m_lm.get_results()[0].input_value(0).get_node()
        lm_sliced = ov.opset13.slice(
            lm_logits.output(0), lm_head_start, lm_head_stop, lm_head_step, lm_head_axis
        )
        m_lm.get_results()[0].input(0).replace_source_output(lm_sliced.output(0))
        m_lm.validate_nodes_and_infer_types()
        self.lm_req = core.compile_model(m_lm, device, lm_props).create_infer_request()
        self.beam = np.array([0], dtype=np.int32)
        self._prompt_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

        # Pre-warm default Korean prompt embeddings
        self._get_prompt_embeds("Korean", "")

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        self.emb_req.infer({"input": ids.reshape(1, -1)})
        return self.emb_req.get_output_tensor(0).data[0].copy()

    def _get_prompt_embeds(self, language: str | None, context: str | None) -> tuple[np.ndarray, np.ndarray]:
        lang = (language or "").strip()
        ctx = (context or "").strip()
        key = (lang, ctx)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached
        pre_str = f"<|im_start|>system\n{ctx}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        post_str = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        if lang:
            post_str += f"language {lang}<asr_text>"
        pre_ids = np.array(self.tok.encode(pre_str, add_special_tokens=False), dtype=np.int64)
        post_ids = np.array(self.tok.encode(post_str, add_special_tokens=False), dtype=np.int64)
        pair = (self._embed(pre_ids), self._embed(post_ids))
        if len(self._prompt_cache) > 16:
            self._prompt_cache.clear()
        self._prompt_cache[key] = pair
        return pair

    def _argmax_logits(self, out: np.ndarray) -> np.ndarray:
        idx = out[0].argmax(axis=-1)
        if self.compact_ids is not None:
            return self.compact_ids[idx]
        return idx

    def _ctc_fsm_decode(self, logits: np.ndarray) -> str:
        T_len = logits.shape[0]
        state = 0
        prev = 0
        chars = []
        m0, m1, m2 = self._m0, self._m1, self._m2
        l_ids, v_ids = self._l_ids, self._v_ids
        vocab = self.ctc_vocab
        for t in range(T_len):
            row = logits[t]
            mask = m0 if state == 0 else (m1 if state == 1 else m2)
            if prev != 0 and not mask[prev]:
                best_valid = int(np.argmax(np.where(mask, row, -1e9)))
                idx = prev if row[prev] > row[best_valid] else best_valid
            else:
                idx = int(np.argmax(np.where(mask, row, -1e9)))
            if idx != prev and idx != 0:
                chars.append(vocab[idx])
                if idx in l_ids:
                    state = 1
                elif idx in v_ids:
                    state = 2
                else:
                    state = 0
            prev = idx
        if chars and chars[-1] in CHOSEONG:
            chars.pop()
        return unicodedata.normalize("NFC", "".join(chars)).strip()

    def _draft_from_audio_feats(self, audio_feats: np.ndarray) -> str:
        with torch.no_grad():
            x = torch.from_numpy(audio_feats).float().unsqueeze(0)
            logits = self.ctc_model(x)[0].numpy()
        return self._ctc_fsm_decode(logits)

    def _encode_audio(self, wav: np.ndarray) -> np.ndarray:
        inputs = self.fe(wav, sampling_rate=16000, padding=False, return_tensors="np")
        mel = inputs["input_features"][0]
        n_mel, n_frames = mel.shape
        chunk_frames = 100
        padded_frames = min(chunk_frames, n_frames)
        num_chunks = (n_frames + chunk_frames - 1) // chunk_frames
        padded_tokens = get_feat_extract_output_length(padded_frames)

        padded_feature = np.zeros((num_chunks, n_mel, padded_frames), dtype=np.float32)
        padded_mask = np.zeros((num_chunks, padded_tokens), dtype=np.bool_)
        chunk_toks = []
        total_tokens = 0
        for ci in range(num_chunks):
            off = ci * chunk_frames
            vf = min(chunk_frames, n_frames - off)
            vt = get_feat_extract_output_length(vf)
            chunk_toks.append(vt)
            total_tokens += vt
            padded_mask[ci, :vt] = True
            padded_feature[ci, :, :vf] = mel[:, off : off + vf]

        window_tokens = padded_tokens * (800 // chunk_frames)
        num_windows = (total_tokens + window_tokens - 1) // window_tokens
        self.enc_req.infer({
            "padded_feature": padded_feature,
            "padded_mask_after_cnn": padded_mask,
            "aftercnn_lens": np.array([total_tokens], dtype=np.int64),
            "cu_seqlens": np.array([min(w * window_tokens, total_tokens) for w in range(num_windows + 1)], dtype=np.int32),
        })
        out = self.enc_req.get_output_tensor(0).data
        return np.concatenate([out[ci, :vt, :] for ci, vt in enumerate(chunk_toks)], axis=0)

    def _align_draft(self, prefix_ids: list[int], draft_text: str) -> list[int]:
        pref_txt = self.tok.decode(prefix_ids, skip_special_tokens=True)
        if not pref_txt:
            return self.tok.encode(draft_text, add_special_tokens=False) + [151645]
        sm = difflib.SequenceMatcher(None, pref_txt, draft_text, autojunk=False)
        best_b_end = 0
        for a, b, size in sm.get_matching_blocks():
            if size > 0 and a + size <= len(pref_txt):
                best_b_end = b + size + (len(pref_txt) - (a + size))
        best_b_end = min(len(draft_text), max(0, best_b_end))
        suffix = draft_text[best_b_end:]
        full_ids = self.tok.encode(pref_txt + suffix, add_special_tokens=False) + [151645]
        if len(full_ids) >= len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
            return full_ids[len(prefix_ids) :]
        return self.tok.encode(suffix, add_special_tokens=False) + [151645]

    def transcribe(
        self,
        wav: np.ndarray,
        language: str | None = "Korean",
        context: str | None = None,
        max_new_tokens: int = 300,
    ) -> tuple[str, int, dict]:
        t0 = time.perf_counter()
        audio_feats = self._encode_audio(wav)
        t_enc = time.perf_counter()
        draft_text = self._draft_from_audio_feats(audio_feats)
        t_draft = time.perf_counter()

        pre_emb, post_emb = self._get_prompt_embeds(language, context)
        emb = np.concatenate([pre_emb, audio_feats, post_emb], axis=0)[None, :, :]
        S = emb.shape[1]
        self.lm_req.reset_state()
        self.lm_req.infer({
            "inputs_embeds": emb,
            "attention_mask": np.ones((1, S), dtype=np.int64),
            "position_ids": np.broadcast_to(np.arange(S, dtype=np.int64).reshape(1, 1, S), (3, 1, S)).copy(),
            "beam_idx": self.beam,
            "lm_head_start": np.array([S - 1], dtype=np.int64),
        })
        first_tok = int(self._argmax_logits(self.lm_req.get_output_tensor(0).data)[0])
        t_pf = time.perf_counter()

        gen = [first_tok]
        steps = 0
        if first_tok not in self.EOS_IDS:
            K = self.spec_k
            mask_list = [1] * S
            log_pos = S
            prop_all = self._align_draft(gen, draft_text)
            dpos = 0

            while gen[-1] not in self.EOS_IDS and len(gen) < max_new_tokens:
                rem_cap = max_new_tokens - len(gen)
                n_prop = min(K - 1, max(0, len(prop_all) - dpos), max(0, rem_cap - 1))
                prop = prop_all[dpos : dpos + n_prop]
                raw_ids = [gen[-1]] + prop
                B_real = len(raw_ids)
                if n_prop >= 1 and B_real < K:
                    batch_ids = raw_ids + [0] * (K - B_real)
                    B = K
                else:
                    batch_ids = raw_ids
                    B = B_real

                step_emb = self._embed(np.array(batch_ids, dtype=np.int64))[None, :, :]
                step_mask = np.array([mask_list + [1] * B_real + [0] * (B - B_real)], dtype=np.int64)
                step_pos = np.broadcast_to(
                    np.arange(log_pos, log_pos + B, dtype=np.int64).reshape(1, 1, B),
                    (3, 1, B),
                ).copy()
                self.lm_req.infer({
                    "inputs_embeds": step_emb,
                    "attention_mask": step_mask,
                    "position_ids": step_pos,
                    "beam_idx": self.beam,
                    "lm_head_start": np.array([0], dtype=np.int64),
                })
                steps += 1
                preds = self._argmax_logits(self.lm_req.get_output_tensor(0).data[:, :B_real, :]).tolist()

                matched = 0
                hit_eos = False
                for i in range(n_prop):
                    if preds[i] == prop[i]:
                        gen.append(preds[i])
                        matched += 1
                        if preds[i] in self.EOS_IDS:
                            hit_eos = True
                            break
                    else:
                        gen.append(preds[i])
                        if preds[i] in self.EOS_IDS:
                            hit_eos = True
                        break
                else:
                    gen.append(preds[n_prop])
                    if preds[n_prop] in self.EOS_IDS:
                        hit_eos = True

                n_valid_kv = 1 + matched
                log_pos += n_valid_kv
                mask_list.extend([1] * n_valid_kv + [0] * (B - n_valid_kv))

                if hit_eos or len(gen) >= max_new_tokens:
                    break

                if matched == n_prop and dpos + matched < len(prop_all) and prop_all[dpos + matched] == gen[-1]:
                    dpos = dpos + matched + 1
                else:
                    prop_all = self._align_draft(gen, draft_text)
                    dpos = 0

        t_end = time.perf_counter()
        text = self.tok.decode([x for x in gen if x not in self.EOS_IDS], skip_special_tokens=True).strip()
        # Strip any accidental language prefix if language was None
        if "<asr_text>" in text:
            text = text.split("<asr_text>", 1)[1].strip()
        stats = {
            "enc_ms": round((t_enc - t0) * 1000.0, 2),
            "draft_ms": round((t_draft - t_enc) * 1000.0, 2),
            "pf_ms": round((t_pf - t_draft) * 1000.0, 2),
            "dec_ms": round((t_end - t_pf) * 1000.0, 2),
            "steps": steps,
        }
        return text, len(gen), stats
