# %% [markdown]
# ### CNN + local context + stressed

# %%
from pathlib import Path
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report

# %%
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device

# %%
data_path = Path("final_labeled_dataset.csv")
df = pd.read_csv(data_path)

df = df.dropna(subset=["word", "i_index", "gold_label"]).copy()

df["word"] = df["word"].astype(str)
df["gold_label"] = df["gold_label"].astype(str)
df["group_word"] = df["word"].str.casefold()

df.shape

# %%
TARGET_MARKER = "@"
WRITTEN_VOWELS = set("aeiouyæøåAEIOUYÆØÅ")

def make_marked_word(row):
    word = str(row["word"])
    i_index = int(row["i_index"])
    return word[:i_index] + TARGET_MARKER + word[i_index + 1:]


def make_local_context(row, window=3):
    word = str(row["word"])
    i_index = int(row["i_index"])

    left = word[max(0, i_index - window):i_index]
    right = word[i_index + 1:i_index + 1 + window]

    return left + TARGET_MARKER + right


def parse_ipa_vowels(value):
    if pd.isna(value):
        return []

    vowels = []

    for item in str(value).split("|"):
        item = item.strip()

        if not item or item.lower() == "nan":
            continue

        if item.startswith("[") and item.endswith("]"):
            item = item[1:-1]

        vowels.append(item)

    return vowels


def target_vowel_index(row):
    marked_word = str(row["marked_word"])
    target_pos = marked_word.find(TARGET_MARKER)

    if target_pos == -1:
        return None

    return sum(
        1 for ch in marked_word[:target_pos]
        if ch in WRITTEN_VOWELS
    )


def stressed_vowel_index(row):
    ipa = str(row["ipa"])
    stress_pos = ipa.find("ˈ")

    if stress_pos == -1:
        return None

    vowels = parse_ipa_vowels(row["ipa_vowels"])

    cursor = 0
    vowel_positions = []

    for vowel in vowels:
        pos = ipa.find(vowel, cursor)

        if pos == -1:
            vowel_positions.append(None)
        else:
            vowel_positions.append(pos)
            cursor = pos + len(vowel)

    for idx, pos in enumerate(vowel_positions):
        if pos is not None and pos > stress_pos:
            return idx

    return None


def stress_relation(row):
    target_idx = target_vowel_index(row)
    stress_idx = stressed_vowel_index(row)
    vowels = parse_ipa_vowels(row["ipa_vowels"])

    if target_idx is None:
        return "unclear"

    if stress_idx is None:
        return "no_stress"

    if target_idx >= len(vowels):
        return "unclear"

    if target_idx == stress_idx:
        return "target"

    if target_idx < stress_idx:
        return "after"

    return "before"


def add_features(df):
    df = df.copy()

    df["marked_word"] = df.apply(make_marked_word, axis=1)
    df["local_context_3"] = df.apply(
        lambda row: make_local_context(row, window=3),
        axis=1
    )

    df["stress_relation"] = df.apply(stress_relation, axis=1)

    df["target_i_stressed"] = (df["stress_relation"] == "target").astype(int)
    df["stress_after_target_i"] = (df["stress_relation"] == "after").astype(int)
    df["stress_before_target_i"] = (df["stress_relation"] == "before").astype(int)

    return df


df = add_features(df)

df[[
    "word",
    "marked_word",
    "local_context_3",
    "stress_relation",
    "target_i_stressed",
    "stress_after_target_i",
    "stress_before_target_i",
    "gold_label"
]].head()

# %%
FEATURE_COLUMN = "local_context_3"

EXTRA_FEATURE_COLUMNS = [
    "target_i_stressed",
    "stress_after_target_i",
    "stress_before_target_i",
]

all_labels = sorted(df["gold_label"].astype(str).unique())

label2id = {label: i for i, label in enumerate(all_labels)}
id2label = {i: label for label, i in label2id.items()}

num_labels = len(all_labels)

num_labels, all_labels[:10]

# %%
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

def build_char_vocab(train_texts):
    chars = sorted(set("".join(train_texts)))

    char2id = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    for ch in chars:
        char2id[ch] = len(char2id)

    return char2id


def crop_around_target(text, max_len, target_marker=TARGET_MARKER):
    text = str(text)

    if len(text) <= max_len:
        return text

    target_pos = text.find(target_marker)

    if target_pos == -1:
        return text[:max_len]

    half = max_len // 2
    start = target_pos - half
    start = max(0, start)
    start = min(start, len(text) - max_len)

    return text[start:start + max_len]


def encode_text(text, char2id, max_len):
    pad_id = char2id[PAD_TOKEN]
    unk_id = char2id[UNK_TOKEN]

    text = crop_around_target(text, max_len)

    ids = [char2id.get(ch, unk_id) for ch in text]

    if len(ids) < max_len:
        ids = ids + [pad_id] * (max_len - len(ids))
    else:
        ids = ids[:max_len]

    return ids

# %%
class CharDataset(Dataset):
    def __init__(self, df, feature_column, char2id, max_len):
        self.texts = df[feature_column].fillna("").astype(str).tolist()
        self.labels = df["gold_label"].astype(str).map(label2id).tolist()
        self.extra_features = df[EXTRA_FEATURE_COLUMNS].astype("float32").values

        self.char2id = char2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        input_ids = torch.tensor(
            encode_text(self.texts[idx], self.char2id, self.max_len),
            dtype=torch.long
        )

        extra_features = torch.tensor(
            self.extra_features[idx],
            dtype=torch.float32
        )

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "extra_features": extra_features,
            "label": label
        }

# %%
class CharCNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_labels,
        pad_id,
        num_extra_features,
        emb_dim=64,
        num_filters=128,
        kernel_sizes=(2, 3, 4),
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            emb_dim,
            padding_idx=pad_id
        )

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=emb_dim,
                out_channels=num_filters,
                kernel_size=k
            )
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)

        cnn_output_dim = num_filters * len(kernel_sizes)

        self.classifier = nn.Linear(
            cnn_output_dim + num_extra_features,
            num_labels
        )

    def forward(self, input_ids, extra_features):
        x = self.embedding(input_ids)
        x = x.transpose(1, 2)

        pooled = []

        for conv in self.convs:
            h = F.relu(conv(x))
            h = F.max_pool1d(h, kernel_size=h.shape[-1]).squeeze(-1)
            pooled.append(h)

        x = torch.cat(pooled, dim=1)

        x = torch.cat([x, extra_features], dim=1)

        x = self.dropout(x)

        logits = self.classifier(x)

        return logits

# %%
def evaluate(model, loader, criterion):
    model.eval()

    all_true = []
    all_pred = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            extra_features = batch["extra_features"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, extra_features)
            loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)

            total_loss += loss.item() * len(labels)
            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)

    true_labels = [id2label[i] for i in all_true]
    pred_labels = [id2label[i] for i in all_pred]

    accuracy = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted", zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "true_labels": true_labels,
        "pred_labels": pred_labels
    }

# %%
def run_one_cnn_fold(train_df, val_df, test_df, feature_column, fold):
    set_seed(42 + fold)

    train_texts = train_df[feature_column].fillna("").astype(str).tolist()
    char2id = build_char_vocab(train_texts)

    all_texts_for_length = (
        train_df[feature_column].fillna("").astype(str).tolist()
        + val_df[feature_column].fillna("").astype(str).tolist()
        + test_df[feature_column].fillna("").astype(str).tolist()
    )

    max_len = max(len(text) for text in all_texts_for_length)
    max_len = max(4, min(max_len, 120))

    pad_id = char2id[PAD_TOKEN]

    train_ds = CharDataset(train_df, feature_column, char2id, max_len)
    val_ds = CharDataset(val_df, feature_column, char2id, max_len)
    test_ds = CharDataset(test_df, feature_column, char2id, max_len)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = CharCNNClassifier(
        vocab_size=len(char2id),
        num_labels=num_labels,
        pad_id=pad_id,
        num_extra_features=len(EXTRA_FEATURE_COLUMNS),
        emb_dim=64,
        num_filters=128,
        kernel_sizes=(2, 3, 4),
        dropout=0.3
    ).to(device)

    train_label_ids = train_df["gold_label"].astype(str).map(label2id).to_numpy()
    counts = np.bincount(train_label_ids, minlength=num_labels)

    weights = np.zeros(num_labels, dtype=np.float32)

    for i, count in enumerate(counts):
        if count > 0:
            weights[i] = len(train_label_ids) / (num_labels * count)
        else:
            weights[i] = 0.0

    weights = np.clip(weights, 0.0, 3.0)

    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    EPOCHS = 20
    PATIENCE = 4

    best_val_f1 = -1
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            extra_features = batch["extra_features"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            logits = model(input_ids, extra_features)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        train_loss = total_loss / len(train_loader.dataset)
        val_metrics = evaluate(model, val_loader, criterion)

        print(
            f"Fold {fold} | Epoch {epoch:02d} | "
            f"train loss={train_loss:.4f} | "
            f"val acc={val_metrics['accuracy']:.4f} | "
            f"val macro F1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, criterion)

    return test_metrics

# %%
outer_cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X = df[FEATURE_COLUMN].fillna("").astype(str).to_numpy()
y = df["gold_label"].astype(str).to_numpy()
groups = df["group_word"].to_numpy()

fold_results = []
prediction_rows = []

all_true = []
all_pred = []

# %%
for fold, (train_val_idx, test_idx) in enumerate(
    outer_cv.split(X, y, groups),
    start=1
):
    train_val_df = df.iloc[train_val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    inner_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=100 + fold
    )

    X_inner = train_val_df[FEATURE_COLUMN].fillna("").astype(str).to_numpy()
    y_inner = train_val_df["gold_label"].astype(str).to_numpy()
    groups_inner = train_val_df["group_word"].to_numpy()

    inner_train_idx, val_idx = next(
        inner_cv.split(X_inner, y_inner, groups_inner)
    )

    train_df = train_val_df.iloc[inner_train_idx].copy()
    val_df = train_val_df.iloc[val_idx].copy()

    print("=" * 70)
    print(f"Fold {fold}")
    print("Train rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Test rows:", len(test_df))
    print("Train words:", train_df["group_word"].nunique())
    print("Validation words:", val_df["group_word"].nunique())
    print("Test words:", test_df["group_word"].nunique())

    test_metrics = run_one_cnn_fold(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_column=FEATURE_COLUMN,
        fold=fold
    )

    fold_results.append({
        "model": "CNN local context + stress relation",
        "fold": fold,
        "feature_column": FEATURE_COLUMN,
        "extra_features": "stress_relation",
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "weighted_f1": test_metrics["weighted_f1"],
        "n_test_rows": len(test_df),
        "n_test_words": test_df["group_word"].nunique()
    })

    fold_predictions = test_df.copy()
    fold_predictions["model"] = "CNN local context + stress relation"
    fold_predictions["fold"] = fold
    fold_predictions["prediction"] = test_metrics["pred_labels"]
    fold_predictions["correct"] = (
        fold_predictions["gold_label"].astype(str)
        == fold_predictions["prediction"].astype(str)
    )

    prediction_rows.append(fold_predictions)

    all_true.extend(test_metrics["true_labels"])
    all_pred.extend(test_metrics["pred_labels"])

    print()
    print(f"Fold {fold} test accuracy:", test_metrics["accuracy"])
    print(f"Fold {fold} test macro F1:", test_metrics["macro_f1"])
    print(f"Fold {fold} test weighted F1:", test_metrics["weighted_f1"])

# %%
part8_cv_results = pd.DataFrame(fold_results)
part8_predictions = pd.concat(prediction_rows, ignore_index=True)

part8_cv_results

# %%
print("Mean accuracy:", part8_cv_results["accuracy"].mean())
print("Std accuracy:", part8_cv_results["accuracy"].std())

print("Mean macro F1:", part8_cv_results["macro_f1"].mean())
print("Std macro F1:", part8_cv_results["macro_f1"].std())

print("Mean weighted F1:", part8_cv_results["weighted_f1"].mean())
print("Std weighted F1:", part8_cv_results["weighted_f1"].std())

print()
print("Overall classification report:")
print(classification_report(
    all_true,
    all_pred,
    labels=all_labels,
    digits=3,
    zero_division=0
))


