"""Fine-tune a wav2vec2-style model with a new CTC head that outputs IPA phones.

Example (full fine-tune of the Danish Røst model):
    python train_ctc.py --base-model CoRal-project/roest-v3-wav2vec2-315m \
        --data-dir data --out-dir runs/roest_full

Example (phoneme model as comparison, head rows warm-started from its own IPA head):
    python train_ctc.py --base-model facebook/wav2vec2-xlsr-53-espeak-cv-ft \
        --data-dir data --out-dir runs/xlsr_espeak_full --warm-start-head

Strategies: default = full fine-tune (CNN feature encoder frozen);
  --freeze-layers N   also freeze the first N transformer layers
  --lora-r R          LoRA on attention projections (encoder otherwise frozen) + trainable head
  --head-only         freeze everything except the CTC head (cheap baseline)
The best checkpoint (lowest dev PER) is written to OUT/best as a normal HF model + vocab.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from common import (TARGET_SR, WORD_SEP, Vocab, edit_distance, load_audio, normalize_wave,
                    read_manifest, strip_sep)
from ctc_infer import META_FILE, autocast_ctx, collate_waves, make_batches, pick_amp, predict


# --------------------------------------------------------------------------- data
class SegmentDataset(torch.utils.data.Dataset):
    def __init__(self, rows, vocab: Vocab, speed_perturb: list[float] | None = None):
        self.rows = rows
        self.labels = [vocab.encode(r["phones"].split()) for r in rows]
        self.speed = speed_perturb

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = load_audio(self.rows[i]["path"])
        if self.speed:
            f = random.choice(self.speed)
            if f != 1.0:   # f > 1 = faster = shorter
                up, down = 100, int(round(100 * f))
                x = resample_poly(x, up, down).astype("float32")
        return x, self.labels[i]


class Collator:
    def __init__(self, do_normalize, use_attention_mask, min_len=0):
        self.do_normalize, self.use_attention_mask, self.min_len = do_normalize, use_attention_mask, min_len

    def __call__(self, items):
        waves, labels = zip(*items)
        batch, lens = collate_waves(list(waves), self.do_normalize, self.use_attention_mask, self.min_len)
        lab = torch.full((len(labels), max(len(l) for l in labels)), -100, dtype=torch.long)
        for j, l in enumerate(labels):
            lab[j, : len(l)] = torch.tensor(l, dtype=torch.long)
        batch["labels"] = lab
        return batch


# --------------------------------------------------------------------------- model
def load_base_vocab(base: str) -> dict[str, int] | None:
    p = Path(base) / "vocab.json"
    if not p.exists():
        try:
            from huggingface_hub import hf_hub_download
            p = Path(hf_hub_download(base, "vocab.json"))
        except Exception as e:  # noqa: BLE001
            print(f"  could not fetch vocab.json of {base}: {e}")
            return None
    v = json.loads(p.read_text(encoding="utf-8"))
    if v and all(isinstance(x, dict) for x in v.values()):   # multilingual layout {lang: {tok: id}}
        v = next(iter(v.values()))
    return v


def build_model(args, vocab: Vocab):
    from transformers import AutoConfig, AutoModelForCTC
    cfg = AutoConfig.from_pretrained(args.base_model)
    overrides = dict(vocab_size=len(vocab), pad_token_id=0, ctc_loss_reduction="mean", ctc_zero_infinity=True,
                     mask_time_prob=args.mask_time_prob, mask_time_length=args.mask_time_length,
                     mask_feature_prob=args.mask_feature_prob, mask_feature_length=args.mask_feature_length,
                     layerdrop=args.layerdrop, final_dropout=args.final_dropout)
    overrides = {k: v for k, v in overrides.items() if hasattr(cfg, k) or k == "vocab_size"}
    model = AutoModelForCTC.from_pretrained(args.base_model, ignore_mismatched_sizes=True, **overrides)

    if args.warm_start_head:
        base_vocab = load_base_vocab(args.base_model)
        if base_vocab:
            old = AutoModelForCTC.from_pretrained(args.base_model)
            W, b = old.lm_head.weight.data, old.lm_head.bias.data
            norm = {unicodedata.normalize("NFD", t): i for t, i in base_vocab.items()}
            special = {0: cfg.pad_token_id, vocab.idx[WORD_SEP]: norm.get("|", norm.get(" "))}
            copied = []
            with torch.no_grad():
                for new_id, tok in enumerate(vocab.tokens):
                    old_id = special.get(new_id, norm.get(tok))
                    if old_id is not None and old_id < W.shape[0]:
                        model.lm_head.weight[new_id] = W[old_id]
                        model.lm_head.bias[new_id] = b[old_id]
                        copied.append(tok)
            del old
            print(f"  warm-started {len(copied)}/{len(vocab)} head rows from base vocab; "
                  f"new (random) rows: {[t for t in vocab.tokens if t not in copied]}")

    model.freeze_feature_encoder()
    base = getattr(model, model.base_model_prefix)
    if args.head_only:
        for n, p in model.named_parameters():
            p.requires_grad = "lm_head" in n
    elif args.freeze_layers > 0:
        for mod in (getattr(base, "feature_projection", None), getattr(base.encoder, "pos_conv_embed", None)):
            for p in (mod.parameters() if mod is not None else []):
                p.requires_grad = False
        for layer in base.encoder.layers[: args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    if args.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], modules_to_save=["lm_head"])
        model = get_peft_model(model, lcfg)
    if args.grad_ckpt:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"  trainable params: {n_tr / 1e6:.1f}M / {n_all / 1e6:.1f}M")
    return model, cfg


def preprocessing_meta(args, cfg):
    do_norm, use_mask = True, True
    try:
        from transformers import AutoFeatureExtractor
        fe = AutoFeatureExtractor.from_pretrained(args.base_model)
        do_norm = bool(getattr(fe, "do_normalize", True))
        use_mask = bool(getattr(fe, "return_attention_mask", True))
    except Exception:  # noqa: BLE001
        fe = None
    if getattr(cfg, "feat_extract_norm", "layer") == "group":   # base-size wav2vec2: no attention mask
        use_mask = False
    return fe, {"base_model": args.base_model, "do_normalize": do_norm, "use_attention_mask": use_mask,
                "sampling_rate": TARGET_SR}


def save_model(model, out: Path, vocab: Vocab, meta: dict, fe, args):
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    vocab.save(out / "vocab.json")
    (out / META_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=1, ensure_ascii=False), encoding="utf-8")
    if fe is not None:
        fe.save_pretrained(str(out))


# --------------------------------------------------------------------------- eval
def dev_per(model, vocab, meta, rows, device, amp, max_seconds):
    preds = predict(model, vocab, meta, [r["path"] for r in rows], device, max_seconds, amp)
    tot = {"all": [0, 0], "utt": [0, 0], "word": [0, 0]}
    for r, p in zip(rows, preds):
        ref = strip_sep(r["phones"].split())
        e = edit_distance(ref, strip_sep(p["phones"]))
        for k in ("all", r.get("type", "utt")):
            if k in tot:
                tot[k][0] += e
                tot[k][1] += len(ref)
    return {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in tot.items()}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="HF id or local dir of a wav2vec2-style CTC model")
    ap.add_argument("--data-dir", default="data", help="output of prepare_danpass.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-types", default="utt,word", help="segment types used for training")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (debug)")
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=5e-4, help="learning rate of the new CTC head")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--batch-seconds", type=float, default=160.0, help="padded audio seconds per batch")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--freeze-layers", type=int, default=0)
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warm-start-head", action="store_true", help="copy head rows for phones the base model already knows")
    ap.add_argument("--mask-time-prob", type=float, default=0.05)
    ap.add_argument("--mask-time-length", type=int, default=10)
    ap.add_argument("--mask-feature-prob", type=float, default=0.0)
    ap.add_argument("--mask-feature-length", type=int, default=10)
    ap.add_argument("--layerdrop", type=float, default=0.05)
    ap.add_argument("--final-dropout", type=float, default=0.1)
    ap.add_argument("--speed-perturb", default="", help="e.g. '0.9,1.0,1.1'")
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--patience", type=int, default=6, help="epochs without dev improvement before stopping")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(args.precision, device)
    vocab = Vocab.load(data / "vocab.json")

    types = set(args.train_types.split(","))
    train_rows = [r for r in read_manifest(data / "train.csv") if r["type"] in types and float(r["dur"]) <= args.max_dur]
    dev_rows = read_manifest(data / "dev.csv")
    # CTC needs at least as many frames (~50/s) as label tokens
    ok = [r for r in train_rows if float(r["dur"]) * 49 >= 1.1 * len(r["phones"].split())]
    if len(ok) < len(train_rows):
        print(f"  dropped {len(train_rows) - len(ok)} train segments too short for their label")
    train_rows = ok
    print(f"device={device} amp={amp} | train {len(train_rows)} segs "
          f"({sum(float(r['dur']) for r in train_rows) / 3600:.2f} h) | dev {len(dev_rows)} segs | vocab {len(vocab)}")

    model, cfg = build_model(args, vocab)
    model.to(device)
    fe, meta = preprocessing_meta(args, cfg)

    head = [p for n, p in model.named_parameters() if p.requires_grad and "lm_head" in n]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and "lm_head" not in n]
    groups = [{"params": head, "lr": args.head_lr}] + ([{"params": rest, "lr": args.lr}] if rest else [])
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    speed = [float(s) for s in args.speed_perturb.split(",")] if args.speed_perturb else None
    ds = SegmentDataset(train_rows, vocab, speed)
    # SpecAugment masks spans of mask_time_length frames (20 ms each); a batch of very short
    # word segments must be padded so the padded sequence is longer than one span
    min_len = (2 * args.mask_time_length + 2) * 320 if args.mask_time_prob > 0 else 0
    if min_len and not meta["use_attention_mask"]:
        print("  note: model uses no attention mask, so batch padding for short segments is not masked")
    collate = Collator(meta["do_normalize"], meta["use_attention_mask"], min_len)
    durs = [float(r["dur"]) * (max(speed) if speed else 1.0) for r in train_rows]
    batches = make_batches(durs, args.batch_seconds)
    steps_per_epoch = math.ceil(len(batches) / args.grad_accum)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup_ratio * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.02, (total_steps - s) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))

    log_path = out / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "step", "train_loss", "dev_per", "dev_per_utt", "dev_per_word", "minutes"])
    best, best_state, bad_epochs, step, t0 = float("inf"), None, 0, 0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(batches)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, collate_fn=collate,
                                             num_workers=args.num_workers, persistent_workers=False)
        run_loss, n_loss = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast_ctx(device, amp):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * args.grad_accum
            n_loss += 1
            if (bi + 1) % args.grad_accum == 0 or bi + 1 == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % args.log_every == 0:
                    print(f"  ep {epoch} step {step}/{total_steps} loss {run_loss / n_loss:.3f} "
                          f"lr {sched.get_last_lr()[-1]:.2e}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        res = dev_per(model, vocab, meta, dev_rows, device, amp, args.batch_seconds)
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch}: train loss {run_loss / max(1, n_loss):.3f} | dev PER {res['all']:.4f} "
              f"(utt {res['utt']:.4f}, word {res['word']:.4f}) | {mins:.1f} min", flush=True)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, step, f"{run_loss / max(1, n_loss):.4f}", f"{res['all']:.4f}",
                                    f"{res['utt']:.4f}", f"{res['word']:.4f}", f"{mins:.1f}"])
        if res["all"] < best:
            best, bad_epochs = res["all"], 0
            if args.lora_r > 0:   # keep only the (small) trainable LoRA + head weights in memory
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            else:
                save_model(model, out / "best", vocab, meta, fe, args)
            print(f"  new best dev PER {best:.4f}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  no improvement for {args.patience} epochs, stopping")
                break
        if args.max_steps and step >= args.max_steps:
            break

    if args.lora_r > 0 and best_state is not None:
        model.load_state_dict(best_state, strict=False)
        save_model(model.merge_and_unload(), out / "best", vocab, meta, fe, args)
    print(f"done. best dev PER {best:.4f} -> {out / 'best'}")


if __name__ == "__main__":
    main()
