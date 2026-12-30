"""5-fold Cross-Validation for CharCNN + Proper Noun Feature (Part 6 & Part 7).

Runs both:
  1. CharCNN local context + proper_noun  (Part 6)
  2. CharCNN whole word + proper_noun     (Part 7)

Aligned with the 25-class final_labeled_dataset.csv, 5-fold StratifiedGroupKFold,
and clipped class-weighted CrossEntropyLoss used in Part 8 / CNN_Consistency.
"""

from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = Path("final_labeled_dataset.csv")
OUTPUT_DIR = Path("results/cnn_proper_noun_results")

TARGET_MARKER = "@"
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
EXTRA_FEATURE_COLUMNS = ["proper_noun"]

N_SPLITS = 5
BATCH_SIZE = 128
EPOCHS = 20
PATIENCE = 4


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_features(df):
    out = df.copy()
    out["marked_word"] = out.apply(
        lambda r: str(r["word"])[:int(r["i_index"])] + TARGET_MARKER + str(r["word"])[int(r["i_index"]) + 1:],
        axis=1,
    )
    out["local_context_3"] = out.apply(
        lambda r: (
            str(r["word"])[max(0, int(r["i_index"]) - 3):int(r["i_index"])]
            + TARGET_MARKER
            + str(r["word"])[int(r["i_index"]) + 1:int(r["i_index"]) + 4]
        ),
        axis=1,
    )
    out["proper_noun"] = out["pos"].astype(str).str.lower().str.contains("prop").astype(int)
    return out


def build_char_vocab(train_texts):
    char2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for ch in sorted(set("".join(train_texts))):
        char2id[ch] = len(char2id)
    return char2id


def crop_around_target(text, max_len):
    text = str(text)
    if len(text) <= max_len:
        return text
    pos = text.find(TARGET_MARKER)
    if pos == -1:
        return text[:max_len]
    start = max(0, min(pos - max_len // 2, len(text) - max_len))
    return text[start:start + max_len]


def encode_text(text, char2id, max_len):
    pad_id = char2id[PAD_TOKEN]
    unk_id = char2id[UNK_TOKEN]
    text = crop_around_target(text, max_len)
    ids = [char2id.get(ch, unk_id) for ch in text]
    return (ids + [pad_id] * max_len)[:max_len]


class CharDataset(Dataset):
    def __init__(self, df, feature_column, char2id, max_len, label2id):
        self.texts = df[feature_column].fillna("").astype(str).tolist()
        self.labels = df["gold_label"].astype(str).map(label2id).tolist()
        self.extra = df[EXTRA_FEATURE_COLUMNS].astype("float32").to_numpy()
        self.char2id = char2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(encode_text(self.texts[idx], self.char2id, self.max_len), dtype=torch.long),
            "extra_features": torch.tensor(self.extra[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class CharCNNClassifier(nn.Module):
    def __init__(self, vocab_size, num_labels, pad_id, num_extra_features,
                 emb_dim=64, num_filters=128, kernel_sizes=(2, 3, 4), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes) + num_extra_features, num_labels)

    def forward(self, input_ids, extra_features):
        x = self.embedding(input_ids).transpose(1, 2)
        pooled = [F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).shape[-1]).squeeze(-1) for conv in self.convs]
        x = torch.cat(pooled + [extra_features], dim=1)
        return self.classifier(self.dropout(x))


def evaluate(model, loader, criterion, device, id2label):
    model.eval()
    all_true, all_pred = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["input_ids"].to(device), batch["extra_features"].to(device))
            labels = batch["label"].to(device)
            loss = criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item() * len(labels)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    true_labels = [id2label[i] for i in all_true]
    pred_labels = [id2label[i] for i in all_pred]
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(true_labels, pred_labels),
        "macro_f1": f1_score(true_labels, pred_labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(true_labels, pred_labels, average="weighted", zero_division=0),
        "true_labels": true_labels,
        "pred_labels": pred_labels,
    }


def run_one_fold(train_df, val_df, test_df, feature_column, fold, device, label2id, id2label):
    set_seed(42 + fold)
    num_labels = len(label2id)
    train_texts = train_df[feature_column].fillna("").astype(str).tolist()
    char2id = build_char_vocab(train_texts)
    max_len = max(4, min(max(map(len, train_texts)), 120))

    train_loader = DataLoader(CharDataset(train_df, feature_column, char2id, max_len, label2id), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(CharDataset(val_df, feature_column, char2id, max_len, label2id), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(CharDataset(test_df, feature_column, char2id, max_len, label2id), batch_size=BATCH_SIZE, shuffle=False)

    model = CharCNNClassifier(len(char2id), num_labels, char2id[PAD_TOKEN], len(EXTRA_FEATURE_COLUMNS)).to(device)

    train_y = train_df["gold_label"].astype(str).map(label2id).to_numpy()
    counts = np.bincount(train_y, minlength=num_labels)
    weights = np.zeros(num_labels, dtype=np.float32)
    present = counts > 0
    weights[present] = len(train_y) / (num_labels * counts[present])
    weights = np.clip(weights, 0.0, 3.0)

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"].to(device), batch["extra_features"].to(device))
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            optimizer.step()

        val_res = evaluate(model, val_loader, criterion, device, id2label)
        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return evaluate(model, test_loader, criterion, device, id2label)


def run_experiment(df, feature_column, model_name, device, label2id, id2label):
    print("\n" + "=" * 70)
    print(f"Running: {model_name} (feature={feature_column})")
    print("=" * 70)

    outer_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    X = df[feature_column].fillna("").astype(str).to_numpy()
    y = df["gold_label"].astype(str).to_numpy()
    groups = df["group_word"].to_numpy()

    fold_rows = []
    all_true, all_pred, all_prop = [], [], []

    for fold, (tr_val_idx, te_idx) in enumerate(outer_cv.split(X, y, groups), start=1):
        tr_val_df = df.iloc[tr_val_idx].copy()
        te_df = df.iloc[te_idx].copy()

        inner_cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=100 + fold)
        tr_idx, va_idx = next(inner_cv.split(
            tr_val_df[feature_column].fillna("").astype(str).to_numpy(),
            tr_val_df["gold_label"].astype(str).to_numpy(),
            tr_val_df["group_word"].to_numpy(),
        ))
        tr_df = tr_val_df.iloc[tr_idx].copy()
        va_df = tr_val_df.iloc[va_idx].copy()

        res = run_one_fold(tr_df, va_df, te_df, feature_column, fold, device, label2id, id2label)
        fold_rows.append({
            "model": model_name,
            "fold": fold,
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "weighted_f1": res["weighted_f1"],
        })
        all_true.extend(res["true_labels"])
        all_pred.extend(res["pred_labels"])
        all_prop.extend(te_df["proper_noun"].tolist())

        print(f"Fold {fold} | Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | WgtF1={res['weighted_f1']:.4f}")

    res_df = pd.DataFrame(fold_rows)
    y_t, y_p, is_p = np.array(all_true), np.array(all_pred), np.array(all_prop) == 1

    print(f"\n[{model_name}] 5-Fold Summary:")
    print(f"  Accuracy:    {res_df['accuracy'].mean():.4f} +/- {res_df['accuracy'].std():.4f}")
    print(f"  Macro F1:    {res_df['macro_f1'].mean():.4f} +/- {res_df['macro_f1'].std():.4f}")
    print(f"  Weighted F1: {res_df['weighted_f1'].mean():.4f} +/- {res_df['weighted_f1'].std():.4f}")
    print(f"  Proper nouns (N={is_p.sum()}):     Acc={accuracy_score(y_t[is_p], y_p[is_p]):.4f}")
    print(f"  Non-proper nouns (N={(~is_p).sum()}): Acc={accuracy_score(y_t[~is_p], y_p[~is_p]):.4f}")
    return res_df


def main():
    set_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df = df.dropna(subset=["word", "i_index", "gold_label"]).copy()
    df["word"] = df["word"].astype(str)
    df["gold_label"] = df["gold_label"].astype(str)
    df["group_word"] = df["word"].str.casefold()
    df = add_features(df)

    all_labels = sorted(df["gold_label"].unique())
    label2id = {l: i for i, l in enumerate(all_labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"Loaded {len(df)} rows | {df['group_word'].nunique()} words | {len(all_labels)} labels")

    r6 = run_experiment(df, "local_context_3", "CharCNN local context + proper_noun", device, label2id, id2label)
    r7 = run_experiment(df, "marked_word", "CharCNN whole word + proper_noun", device, label2id, id2label)

    all_res = pd.concat([r6, r7], ignore_index=True)
    all_res.to_csv(OUTPUT_DIR / "cnn_proper_noun_5fold_results.csv", index=False)
    print(f"\nSaved to {OUTPUT_DIR / 'cnn_proper_noun_5fold_results.csv'}")


if __name__ == "__main__":
    main()
