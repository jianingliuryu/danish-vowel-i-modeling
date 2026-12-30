"""Batching + greedy CTC inference shared by training (dev eval), evaluation and TTS transcription."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from common import TARGET_SR, Vocab, greedy_decode, load_audio, normalize_wave

META_FILE = "phone_recognizer.json"


def make_batches(durs: list[float], max_seconds: float, max_items: int = 64) -> list[list[int]]:
    """Length-sorted batches whose padded size (n * longest) stays under max_seconds."""
    order = sorted(range(len(durs)), key=lambda i: durs[i])
    batches, cur, cur_max = [], [], 0.0
    for i in order:
        new_max = max(cur_max, durs[i])
        if cur and (new_max * (len(cur) + 1) > max_seconds or len(cur) >= max_items):
            batches.append(cur)
            cur, new_max = [], durs[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def collate_waves(waves: list[np.ndarray], do_normalize: bool, use_attention_mask: bool, min_len: int = 0):
    """Zero-pad to the longest wave (and at least min_len samples; the padding is masked)."""
    if do_normalize:
        waves = [normalize_wave(w) for w in waves]
    lens = [len(w) for w in waves]
    x = np.zeros((len(waves), max(max(lens), min_len)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.int64)
    for j, w in enumerate(waves):
        x[j, : len(w)] = w
        mask[j, : len(w)] = 1
    batch = {"input_values": torch.from_numpy(x)}
    if use_attention_mask:
        batch["attention_mask"] = torch.from_numpy(mask)
    return batch, torch.tensor(lens, dtype=torch.long)


def autocast_ctx(device: torch.device, dtype):
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def output_lengths(model, lens: torch.Tensor) -> list[int]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return [int(v) for v in base._get_feat_extract_output_lengths(lens)]


@torch.no_grad()
def predict(model, vocab: Vocab, meta: dict, items: list, device, max_seconds: float = 200.0,
            amp_dtype=None, return_logprobs: bool = False) -> list[dict]:
    """items: file paths or 16 kHz numpy arrays. Returns [{'phones', 'conf', 'logprobs'}]."""
    model.eval()
    waves = [load_audio(it) if isinstance(it, (str, Path)) else it for it in items]
    durs = [len(w) / TARGET_SR for w in waves]
    results: list[dict | None] = [None] * len(waves)
    for idx in make_batches(durs, max_seconds):
        batch, lens = collate_waves([waves[i] for i in idx], meta["do_normalize"], meta["use_attention_mask"])
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_ctx(device, amp_dtype):
            logits = model(**batch).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        for j, (i, n) in enumerate(zip(idx, output_lengths(model, lens))):
            lp = logp[j, :n].cpu().numpy()
            ids = lp.argmax(-1)
            nb = ids != 0
            results[i] = {"phones": greedy_decode(ids, vocab),
                          "conf": float(np.exp(lp.max(-1)[nb]).mean()) if nb.any() else 0.0,
                          "logprobs": lp if return_logprobs else None}
    return results


def load_finetuned(model_dir: str | Path, device):
    from transformers import AutoModelForCTC
    model_dir = Path(model_dir)
    model = AutoModelForCTC.from_pretrained(str(model_dir)).to(device).eval()
    vocab = Vocab.load(model_dir / "vocab.json")
    meta = json.loads((model_dir / META_FILE).read_text(encoding="utf-8"))
    if model.config.vocab_size != len(vocab):
        raise ValueError(f"model vocab_size {model.config.vocab_size} != vocab.json {len(vocab)}")
    return model, vocab, meta


def pick_amp(precision: str, device: torch.device):
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return torch.float16
