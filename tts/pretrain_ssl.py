"""Continued self-supervised pretraining of a wav2vec2 model on unlabeled audio (wav2vec 2.0
contrastive + diversity loss, as in the original pretraining). No transcriptions are used.

    python pretrain_ssl.py --base-model facebook/wav2vec2-xls-r-300m \
        --wav-list /work/ATDL_2/PP/data/nst/pretrain_list.csv --out-dir runs/xlsr300m_nst_ssl

Checkpoints (out-dir/step_N, out-dir/final) are normal HF models: pass one as --base-model to
train_ctc.py to fine-tune it on DanPASS. Watch the log: 'ppl' (codevector perplexity) must stay
well above 1; a value collapsing towards 1 means the quantizer collapsed - stop and lower --lr.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from common import TARGET_SR, load_audio
from ctc_infer import autocast_ctx, collate_waves, make_batches, pick_amp


class WavDataset(torch.utils.data.Dataset):
    def __init__(self, paths, max_dur):
        self.paths, self.max_len = paths, int(max_dur * TARGET_SR)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_audio(self.paths[i])
        if len(x) > self.max_len:                       # random crop
            s = random.randint(0, len(x) - self.max_len)
            x = x[s: s + self.max_len]
        return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--wav-list", required=True, help="CSV with columns path, dur")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--batch-seconds", type=float, default=400.0, help="padded audio seconds per forward pass")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--mask-prob", type=float, default=0.65)
    ap.add_argument("--mask-length", type=int, default=10)
    ap.add_argument("--gumbel-max", type=float, default=1.0, help="start temperature (original recipe: 2.0)")
    ap.add_argument("--gumbel-min", type=float, default=0.5)
    ap.add_argument("--gumbel-decay", type=float, default=0.999995)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoFeatureExtractor, Wav2Vec2ForPreTraining
    from transformers.models.wav2vec2.modeling_wav2vec2 import _compute_mask_indices, _sample_negative_indices

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(args.precision, device)

    rows = list(csv.DictReader(open(args.wav_list, encoding="utf-8")))
    paths = [r["path"] for r in rows]
    durs = [min(float(r["dur"]), args.max_dur) for r in rows]
    print(f"device={device} amp={amp} | {len(paths)} files, {sum(durs) / 3600:.1f} h", flush=True)

    model, info = Wav2Vec2ForPreTraining.from_pretrained(args.base_model, output_loading_info=True)
    missing = [k for k in info.get("missing_keys", []) if "quantizer" in k or "project_q" in k or "project_hid" in k]
    if missing:
        print(f"WARNING: pretraining heads not in checkpoint (randomly initialised): {missing}")
    model.freeze_feature_encoder()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    cfg = model.config
    try:
        fe = AutoFeatureExtractor.from_pretrained(args.base_model)
        do_norm = bool(getattr(fe, "do_normalize", True))
    except Exception:  # noqa: BLE001
        fe, do_norm = None, True
    use_mask = getattr(cfg, "feat_extract_norm", "layer") == "layer"

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup, max(0.05, (args.max_steps - s) / max(1, args.max_steps - args.warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))
    ds = WavDataset(paths, args.max_dur)

    def collate(waves):
        batch, lens = collate_waves(list(waves), do_norm, use_mask)
        B, T = batch["input_values"].shape
        Tf = int(model._get_feat_extract_output_lengths(T))
        feat_lens = model._get_feat_extract_output_lengths(lens)
        sub_mask = (torch.arange(Tf)[None, :] < feat_lens[:, None]).long()
        mask = _compute_mask_indices((B, Tf), args.mask_prob, args.mask_length,
                                     attention_mask=sub_mask, min_masks=2)
        neg = _sample_negative_indices((B, Tf), cfg.num_negatives, mask_time_indices=mask)
        batch["mask_time_indices"] = torch.from_numpy(mask)
        batch["sampled_negative_indices"] = torch.from_numpy(neg).long()
        return batch

    log = open(out / "pretrain_log.csv", "a", newline="")
    w = csv.writer(log)
    w.writerow(["step", "loss", "contrastive", "diversity", "ppl", "temp", "lr", "minutes"])
    step, t0, acc = 0, time.time(), {"loss": 0.0, "con": 0.0, "div": 0.0, "ppl": 0.0, "n": 0}

    def save(tag):
        d = out / tag
        model.save_pretrained(str(d))
        if fe is not None:
            fe.save_pretrained(str(d))
        (d / "pretrain_args.json").write_text(json.dumps(vars(args), indent=1))
        print(f"  saved {d}", flush=True)

    while step < args.max_steps:
        batches = make_batches(durs, args.batch_seconds, max_items=128)
        random.shuffle(batches)
        loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, collate_fn=collate,
                                             num_workers=args.num_workers, persistent_workers=False)
        opt.zero_grad(set_to_none=True)
        for bi, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            n_masked = batch["mask_time_indices"].sum().clamp(min=1)
            with autocast_ctx(device, amp):
                o = model(**batch)
            loss = o.loss / n_masked
            scaler.scale(loss / args.grad_accum).backward()
            acc["loss"] += loss.item(); acc["n"] += 1
            acc["con"] += (o.contrastive_loss / n_masked).item()
            acc["div"] += (o.diversity_loss / n_masked).item()
            acc["ppl"] += o.codevector_perplexity.item()
            if (bi + 1) % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            temp = max(args.gumbel_max * args.gumbel_decay ** step, args.gumbel_min)
            model.set_gumbel_temperature(temp)
            if step % args.log_every == 0 or step == 1:
                n = max(1, acc["n"])
                vals = [acc["loss"] / n, acc["con"] / n, acc["div"] / n, acc["ppl"] / n]
                mins = (time.time() - t0) / 60
                print(f"step {step}/{args.max_steps} loss {vals[0]:.3f} (con {vals[1]:.3f}, div {vals[2]:.3f}) "
                      f"ppl {vals[3]:.0f} temp {temp:.3f} lr {sched.get_last_lr()[0]:.2e} | {mins:.1f} min", flush=True)
                w.writerow([step] + [f"{v:.4f}" for v in vals] + [f"{temp:.4f}", f"{sched.get_last_lr()[0]:.2e}", f"{mins:.1f}"])
                log.flush()
                acc = {k: 0.0 for k in acc}; acc["n"] = 0
                if not math.isfinite(vals[0]):
                    raise SystemExit("loss is not finite - lower --lr")
            if step % args.save_every == 0:
                save(f"step_{step}")
            if step >= args.max_steps:
                break
    save("final")
    print("done")


if __name__ == "__main__":
    main()
