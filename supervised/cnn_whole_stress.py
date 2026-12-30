# %% [markdown]
# ### Part9 + Whole Word + Stress Relation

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
FEATURE_COLUMN = "marked_word"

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

    all_confidence = []
    all_gold_probability = []
    all_prediction_margin = []

    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            extra_features = batch["extra_features"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, extra_features)
            loss = criterion(logits, labels)

            probs = F.softmax(logits, dim=1)

            confidence, preds = torch.max(probs, dim=1)

            gold_probability = probs.gather(
                1,
                labels.unsqueeze(1)
            ).squeeze(1)

            top2_probs = torch.topk(probs, k=2, dim=1).values
            prediction_margin = top2_probs[:, 0] - top2_probs[:, 1]

            total_loss += loss.item() * len(labels)

            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())

            all_confidence.extend(confidence.cpu().numpy().tolist())
            all_gold_probability.extend(gold_probability.cpu().numpy().tolist())
            all_prediction_margin.extend(prediction_margin.cpu().numpy().tolist())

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
        "pred_labels": pred_labels,
        "confidence": all_confidence,
        "gold_probability": all_gold_probability,
        "prediction_margin": all_prediction_margin,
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
    fold_predictions["model"] = "CNN whole word + stress relation"
    fold_predictions["fold"] = fold
    fold_predictions["prediction"] = test_metrics["pred_labels"]
    fold_predictions["confidence"] = test_metrics["confidence"]
    fold_predictions["gold_probability"] = test_metrics["gold_probability"]
    fold_predictions["prediction_margin"] = test_metrics["prediction_margin"]

    fold_predictions["correct"] = (
            fold_predictions["gold_label"].astype(str)
            == fold_predictions["prediction"].astype(str)
        )

    fold_predictions["high_confidence_error"] = (
        ~fold_predictions["correct"]
        & (fold_predictions["confidence"] >= 0.80)
    )
    

    prediction_rows.append(fold_predictions)

    all_true.extend(test_metrics["true_labels"])
    all_pred.extend(test_metrics["pred_labels"])

    print()
    print(f"Fold {fold} test accuracy:", test_metrics["accuracy"])
    print(f"Fold {fold} test macro F1:", test_metrics["macro_f1"])
    print(f"Fold {fold} test weighted F1:", test_metrics["weighted_f1"])

# %%
part9_cv_results = pd.DataFrame(fold_results)
part9_predictions = pd.concat(prediction_rows, ignore_index=True)

part9_cv_results

# %%
print("Mean accuracy:", part9_cv_results["accuracy"].mean())
print("Std accuracy:", part9_cv_results["accuracy"].std())

print("Mean macro F1:", part9_cv_results["macro_f1"].mean())
print("Std macro F1:", part9_cv_results["macro_f1"].std())

print("Mean weighted F1:", part9_cv_results["weighted_f1"].mean())
print("Std weighted F1:", part9_cv_results["weighted_f1"].std())

print()
print("Overall classification report:")
print(classification_report(
    all_true,
    all_pred,
    labels=all_labels,
    digits=3,
    zero_division=0
))

# %%


output_dir = Path("cross_validation_error_analysis")
output_dir.mkdir(exist_ok=True)

MODEL_NAME = "Part9_CNN_WholeWord_StressRelation_CV"

predictions = part9_predictions.copy()

# %%
all_errors = predictions[
    predictions["gold_label"].astype(str) != predictions["prediction"].astype(str)
].copy()

all_errors["error_pair"] = (
    "gold=" + all_errors["gold_label"].astype(str)
    + " | pred=" + all_errors["prediction"].astype(str)
)

all_errors["error_pair_count"] = (
    all_errors
    .groupby("error_pair")["error_pair"]
    .transform("size")
)

all_errors = all_errors.sort_values(
    ["error_pair_count", "error_pair", "word"],
    ascending=[False, True, True]
)

all_errors.head(50)

# %%
cols = [
    "model",
    "fold",
    "word",
    "ipa",
    "pos",
    "i_occurrence",
    "i_index",
    "marked_word",
    "local_context_3",
    "stress_relation",
    "target_i_stressed",
    "stress_after_target_i",
    "stress_before_target_i",
    "gold_label",
    "prediction",
    "confidence",
    "gold_probability",
    "prediction_margin",
    "high_confidence_error",
    "error_pair",
    "error_pair_count",
    "label_source",
    "phonetic_realization",
    "phonetic_role",
    "alignment_status",
]

cols = [col for col in cols if col in all_errors.columns]

all_errors_csv = output_dir / f"{MODEL_NAME}_all_errors.csv"

all_errors[cols].to_csv(all_errors_csv, index=False)

all_errors_csv

# %%
error_type_summary = (
    all_errors
    .groupby(["gold_label", "prediction", "error_pair"])
    .agg(
        error_count=("word", "size"),
        n_words=("word", lambda x: x.astype(str).str.casefold().nunique()),
        examples=("word", lambda x: ", ".join(sorted(x.astype(str).unique())[:20])),
        folds=("fold", lambda x: ", ".join(map(str, sorted(x.unique()))))
    )
    .reset_index()
    .sort_values(["error_count", "n_words"], ascending=[False, False])
)

error_type_summary_csv = output_dir / f"{MODEL_NAME}_error_type_summary.csv"

error_type_summary.to_csv(error_type_summary_csv, index=False)

error_type_summary.head(50)

# %%
one_example_each_error_type = (
    all_errors
    .sort_values(["error_pair_count", "error_pair", "word"], ascending=[False, True, True])
    .groupby("error_pair", as_index=False)
    .head(1)
)

one_example_csv = output_dir / f"{MODEL_NAME}_one_example_each_error_type.csv"

one_example_each_error_type[cols].to_csv(one_example_csv, index=False)

one_example_each_error_type[cols].head(50)

# %%
def join_unique(x, max_items=10):
    values = sorted(pd.Series(x).dropna().astype(str).unique())
    return " | ".join(values[:max_items])


predictions["error_confidence"] = predictions["confidence"].where(
    ~predictions["correct"]
)

word_error_summary = (
    predictions
    .groupby(predictions["word"].astype(str).str.casefold())
    .agg(
        word=("word", "first"),
        n_occurrences=("word", "size"),
        n_errors=("correct", lambda x: (~x).sum()),
        error_rate=("correct", lambda x: (~x).mean()),

        mean_confidence=("confidence", "mean"),
        max_confidence=("confidence", "max"),
        mean_error_confidence=("error_confidence", "mean"),
        max_error_confidence=("error_confidence", "max"),
        mean_gold_probability=("gold_probability", "mean"),
        mean_prediction_margin=("prediction_margin", "mean"),
        n_high_confidence_errors=("high_confidence_error", "sum"),

        gold_labels=("gold_label", join_unique),
        predicted_labels=("prediction", join_unique),
        stress_relations=("stress_relation", join_unique),
        pos_tags=("pos", join_unique),
        examples_context=("local_context_3", join_unique),
        ipa_examples=("ipa", join_unique),

        label_sources=("label_source", join_unique),
        phonetic_realizations=("phonetic_realization", join_unique),
        phonetic_roles=("phonetic_role", join_unique),
        alignment_statuses=("alignment_status", join_unique),
    )
    .reset_index(drop=True)
    .sort_values(
        ["n_high_confidence_errors", "error_rate", "n_errors", "max_error_confidence"],
        ascending=[False, False, False, False]
    )
)

word_error_summary.to_csv(
    output_dir / f"{MODEL_NAME}_word_error_summary_with_confidence_and_pos.csv",
    index=False
)

word_error_summary.head(50)

# %%
from pathlib import Path
import pandas as pd
import numpy as np

output_dir = Path("cross_validation_error_analysis")
output_dir.mkdir(exist_ok=True)

MODEL_NAME = "Part9_CNN_WholeWord_StressRelation_CV"

predictions = part9_predictions.copy()

# %%
TARGET_MARKER = "@"

def make_right_context(row, window=3):
    word = str(row["word"])
    i_index = int(row["i_index"])

    right = word[i_index + 1:i_index + 1 + window]

    return TARGET_MARKER + right


def make_left_context(row, window=3):
    word = str(row["word"])
    i_index = int(row["i_index"])

    left = word[max(0, i_index - window):i_index]

    return left + TARGET_MARKER


def make_left1_right3_context(row):
    word = str(row["word"])
    i_index = int(row["i_index"])

    left = word[max(0, i_index - 1):i_index]
    right = word[i_index + 1:i_index + 4]

    return left + TARGET_MARKER + right


def make_right_context_2(row):
    word = str(row["word"])
    i_index = int(row["i_index"])

    right = word[i_index + 1:i_index + 3]

    return TARGET_MARKER + right


predictions["right_context_3"] = predictions.apply(
    lambda row: make_right_context(row, window=3),
    axis=1
)

predictions["right_context_2"] = predictions.apply(
    make_right_context_2,
    axis=1
)

predictions["left_context_3"] = predictions.apply(
    lambda row: make_left_context(row, window=3),
    axis=1
)

predictions["left1_right3_context"] = predictions.apply(
    make_left1_right3_context,
    axis=1
)

predictions[[
    "word",
    "marked_word",
    "local_context_3",
    "right_context_3",
    "right_context_2",
    "left_context_3",
    "left1_right3_context",
    "gold_label",
    "prediction",
    "correct"
]].head()

# %%
def find_lexical_contrasts(predictions, pattern_col, min_words=2):
    rows = []

    for pattern, group in predictions.groupby(pattern_col):
        group = group.copy()

        n_words = group["word"].astype(str).str.casefold().nunique()
        gold_labels = sorted(group["gold_label"].astype(str).unique())
        pred_labels = sorted(group["prediction"].astype(str).unique())

        if n_words < min_words:
            continue

        if len(gold_labels) < 2:
            continue

        accuracy = (
            group["gold_label"].astype(str)
            == group["prediction"].astype(str)
        ).mean()

        examples_by_gold = []

        for label, label_group in group.groupby("gold_label"):
            example_words = sorted(
                label_group["word"].astype(str).unique()
            )[:15]

            examples_by_gold.append(
                f"{label}: {', '.join(example_words)}"
            )

        examples_by_gold_and_pred = []

        for (gold, pred), sub in group.groupby(["gold_label", "prediction"]):
            example_words = sorted(
                sub["word"].astype(str).unique()
            )[:10]

            examples_by_gold_and_pred.append(
                f"gold={gold}, pred={pred}: {', '.join(example_words)}"
            )

        rows.append({
            "pattern_type": pattern_col,
            "pattern": pattern,
            "n_rows": len(group),
            "n_words": n_words,
            "n_gold_labels": len(gold_labels),
            "gold_labels": " | ".join(gold_labels),
            "predicted_labels": " | ".join(pred_labels),
            "model_accuracy_on_pattern": accuracy,
            "examples_by_gold": " || ".join(examples_by_gold),
            "examples_by_gold_and_prediction": " || ".join(examples_by_gold_and_pred)
        })

    result = pd.DataFrame(rows)

    if len(result) == 0:
        return result

    result = result.sort_values(
        ["n_gold_labels", "n_words", "n_rows"],
        ascending=[False, False, False]
    )

    return result

# %%
contrast_local_context = find_lexical_contrasts(
    predictions,
    pattern_col="local_context_3",
    min_words=2
)

contrast_right3 = find_lexical_contrasts(
    predictions,
    pattern_col="right_context_3",
    min_words=2
)

contrast_right2 = find_lexical_contrasts(
    predictions,
    pattern_col="right_context_2",
    min_words=2
)

contrast_left1_right3 = find_lexical_contrasts(
    predictions,
    pattern_col="left1_right3_context",
    min_words=2
)

# %%
contrast_local_context.head(50)

# %%
contrast_right3.head(50)

# %%
contrast_right2.head(50)

# %%
interesting_contrasts = contrast_right3[
    (contrast_right3["n_words"] >= 5)
    & (contrast_right3["n_gold_labels"] >= 2)
    & (contrast_right3["model_accuracy_on_pattern"] < 0.8)
].copy()

interesting_contrasts.head(50)

# %%
detailed_examples = contrast_right3[
    (contrast_right3["n_words"] >= 5)
    & (contrast_right3["n_words"] <= 100)
    & (contrast_right3["n_gold_labels"] >= 3)
    & (contrast_right3["model_accuracy_on_pattern"] < 0.75)
].copy()

detailed_examples = detailed_examples.sort_values(
    ["model_accuracy_on_pattern", "n_gold_labels", "n_words"],
    ascending=[True, False, False]
)

detailed_examples.head(50)

# %%
VOWELS = set("aeiouyæøåAEIOUYÆØÅ")
TARGET_MARKER = "@"

def char_class(ch):
    if ch == "":
        return "#"
    if ch in VOWELS:
        return "V"
    if ch.isalpha():
        return "C"
    return ch


def make_right_context(row, window=3):
    word = str(row["word"])
    i_index = int(row["i_index"])
    right = word[i_index + 1:i_index + 1 + window]
    return TARGET_MARKER + right.casefold()


def make_leftclass_right3(row):
    word = str(row["word"])
    i_index = int(row["i_index"])

    left = word[i_index - 1] if i_index > 0 else ""
    right = word[i_index + 1:i_index + 4]

    return char_class(left) + TARGET_MARKER + right.casefold()


def make_post_i_cluster(row):
    word = str(row["word"])
    i_index = int(row["i_index"])

    tail = word[i_index + 1:]
    cluster = ""

    for ch in tail:
        if ch in VOWELS:
            break
        cluster += ch.casefold()

    if cluster == "":
        return TARGET_MARKER + "V"

    if len(cluster) == len(tail):
        return TARGET_MARKER + cluster + "#"

    return TARGET_MARKER + cluster + "V"


predictions["right_context_3"] = predictions.apply(
    lambda row: make_right_context(row, window=3),
    axis=1
)

predictions["leftclass_right3"] = predictions.apply(
    make_leftclass_right3,
    axis=1
)

predictions["post_i_cluster"] = predictions.apply(
    make_post_i_cluster,
    axis=1
)

predictions["stress_right3"] = (
    predictions["stress_relation"].astype(str)
    + " + "
    + predictions["right_context_3"].astype(str)
)

# %%
contrast_right3 = find_lexical_contrasts(
    predictions,
    pattern_col="right_context_3",
    min_words=2
)

contrast_leftclass_right3 = find_lexical_contrasts(
    predictions,
    pattern_col="leftclass_right3",
    min_words=2
)

contrast_post_i_cluster = find_lexical_contrasts(
    predictions,
    pattern_col="post_i_cluster",
    min_words=2
)

contrast_stress_right3 = find_lexical_contrasts(
    predictions,
    pattern_col="stress_right3",
    min_words=2
)

# %%
contrast_leftclass_right3.head(50)
contrast_post_i_cluster.head(50)


# %%
find_examples = contrast_leftclass_right3[
    (contrast_leftclass_right3["n_words"] >= 5)
    & (contrast_leftclass_right3["n_words"] <= 100)
    & (contrast_leftclass_right3["n_gold_labels"] >= 2)
    & (contrast_leftclass_right3["model_accuracy_on_pattern"] < 0.8)
].copy()

find_examples.sort_values(
    ["model_accuracy_on_pattern", "n_gold_labels", "n_words"],
    ascending=[True, False, False]
).head(50)

# %%
find_examples.to_csv(
    output_dir / f"{MODEL_NAME}_leftclass_right3_interesting_lexical_contrasts.csv",
    index=False
)

find_examples

# %%
from itertools import combinations
import pandas as pd

def join_unique(x, max_items=5):
    values = sorted(pd.Series(x).dropna().astype(str).unique())
    return " | ".join(values[:max_items])


def make_unique_items(predictions, pattern_col):
    tmp = predictions.copy()

    tmp["word_lower"] = tmp["word"].astype(str).str.casefold()
    tmp["correct_bool"] = (
        tmp["gold_label"].astype(str)
        == tmp["prediction"].astype(str)
    )

    items = (
        tmp
        .groupby([pattern_col, "word_lower", "gold_label"], dropna=False)
        .agg(
            word=("word", "first"),
            ipa=("ipa", join_unique),
            pos=("pos", join_unique),
            marked_word=("marked_word", join_unique),
            local_context_3=("local_context_3", join_unique),
            stress_relation=("stress_relation", join_unique),
            predicted_labels=("prediction", join_unique),
            n_rows=("word", "size"),
            n_errors=("correct_bool", lambda x: int((~x).sum())),
            any_error=("correct_bool", lambda x: bool((~x).any())),
            all_correct=("correct_bool", lambda x: bool(x.all())),
        )
        .reset_index()
        .rename(columns={pattern_col: "pattern"})
    )

    return items


def make_lexical_contrast_pairs(
    predictions,
    pattern_col,
    min_pattern_words=2,
    max_words_per_label=10,
    require_any_error=False,
    require_same_prediction=False
):
    tmp = predictions.copy()
    tmp["word_lower"] = tmp["word"].astype(str).str.casefold()
    tmp["correct_bool"] = (
        tmp["gold_label"].astype(str)
        == tmp["prediction"].astype(str)
    )

    pattern_stats = (
        tmp
        .groupby(pattern_col, dropna=False)
        .agg(
            pattern_n_rows=("word", "size"),
            pattern_n_words=("word_lower", "nunique"),
            pattern_n_gold_labels=("gold_label", lambda x: x.astype(str).nunique()),
            pattern_accuracy=("correct_bool", "mean"),
            pattern_gold_labels=("gold_label", lambda x: " | ".join(sorted(x.astype(str).unique()))),
        )
        .reset_index()
        .rename(columns={pattern_col: "pattern"})
    )

    items = make_unique_items(predictions, pattern_col)

    rows = []

    for pattern, group in items.groupby("pattern"):
        stats_row = pattern_stats[pattern_stats["pattern"] == pattern].iloc[0]

        if stats_row["pattern_n_words"] < min_pattern_words:
            continue

        labels = sorted(group["gold_label"].astype(str).unique())

        if len(labels) < 2:
            continue

        for label1, label2 in combinations(labels, 2):
            group1 = group[group["gold_label"].astype(str) == label1].copy()
            group2 = group[group["gold_label"].astype(str) == label2].copy()

            group1 = group1.sort_values(
                ["any_error", "n_errors", "word"],
                ascending=[False, False, True]
            ).head(max_words_per_label)

            group2 = group2.sort_values(
                ["any_error", "n_errors", "word"],
                ascending=[False, False, True]
            ).head(max_words_per_label)

            for _, r1 in group1.iterrows():
                for _, r2 in group2.iterrows():
                    if r1["word_lower"] == r2["word_lower"]:
                        continue

                    pred_set_1 = set(str(r1["predicted_labels"]).split(" | "))
                    pred_set_2 = set(str(r2["predicted_labels"]).split(" | "))

                    same_prediction = len(pred_set_1.intersection(pred_set_2)) > 0
                    any_error = bool(r1["any_error"] or r2["any_error"])
                    both_errors = bool(r1["any_error"] and r2["any_error"])

                    if require_any_error and not any_error:
                        continue

                    if require_same_prediction and not same_prediction:
                        continue

                    if both_errors:
                        error_status = "both_have_error"
                    elif any_error:
                        error_status = "one_has_error"
                    else:
                        error_status = "both_correct"

                    rows.append({
                        "pattern_type": pattern_col,
                        "pattern": pattern,
                        "pattern_n_rows": stats_row["pattern_n_rows"],
                        "pattern_n_words": stats_row["pattern_n_words"],
                        "pattern_n_gold_labels": stats_row["pattern_n_gold_labels"],
                        "pattern_gold_labels": stats_row["pattern_gold_labels"],
                        "pattern_accuracy": stats_row["pattern_accuracy"],

                        "word_1": r1["word"],
                        "gold_1": r1["gold_label"],
                        "pred_1": r1["predicted_labels"],
                        "any_error_1": r1["any_error"],
                        "marked_word_1": r1["marked_word"],
                        "stress_relation_1": r1["stress_relation"],
                        "ipa_1": r1["ipa"],

                        "word_2": r2["word"],
                        "gold_2": r2["gold_label"],
                        "pred_2": r2["predicted_labels"],
                        "any_error_2": r2["any_error"],
                        "marked_word_2": r2["marked_word"],
                        "stress_relation_2": r2["stress_relation"],
                        "ipa_2": r2["ipa"],

                        "same_prediction": same_prediction,
                        "any_error_in_pair": any_error,
                        "both_errors": both_errors,
                        "error_status": error_status,
                    })

    pair_table = pd.DataFrame(rows)

    if len(pair_table) == 0:
        return pair_table

    pair_table = pair_table.sort_values(
        ["error_status", "pattern_accuracy", "pattern_n_gold_labels", "pattern_n_words"],
        ascending=[True, True, False, False]
    )

    return pair_table

# %%
lexical_pairs = make_lexical_contrast_pairs(
    predictions=predictions,
    pattern_col="leftclass_right3",
    min_pattern_words=2,
    max_words_per_label=10,
    require_any_error=True,
    require_same_prediction=False
)

lexical_pairs.head(100)

# %%
lexical_pairs.to_csv(
    output_dir / f"{MODEL_NAME}_leftclass_right3_lexical_contrast_pairs.csv",
    index=False
)

# %%
collapsed_pairs = make_lexical_contrast_pairs(
    predictions=predictions,
    pattern_col="leftclass_right3",
    min_pattern_words=2,
    max_words_per_label=10,
    require_any_error=True,
    require_same_prediction=True
)

collapsed_pairs.to_csv(
    output_dir / f"{MODEL_NAME}_leftclass_right3_collapsed_prediction_pairs.csv",
    index=False
)

collapsed_pairs.head(100)

# %%
lexical_pairs[
    lexical_pairs["word_1"].astype(str).str.casefold().isin(["fisk", "pisk"])
    | lexical_pairs["word_2"].astype(str).str.casefold().isin(["fisk", "pisk"])
].head(50)

# %%
collapsed_representative = (
    collapsed_pairs
    .sort_values(
        ["pattern_accuracy", "pattern_n_gold_labels", "pattern_n_words"],
        ascending=[True, False, False]
    )
    .groupby("pattern", group_keys=False)
    .head(3)
)

collapsed_representative.to_csv(
    output_dir / f"{MODEL_NAME}_representative_collapsed_lexical_pairs.csv",
    index=False
)

collapsed_representative.head(100)

# %%
collapsed_representative_small_patterns = collapsed_pairs[
    (collapsed_pairs["pattern_n_words"] >= 2)
    & (collapsed_pairs["pattern_n_words"] <= 100)
    & (collapsed_pairs["pattern_n_gold_labels"] >= 2)
    & (collapsed_pairs["pattern_accuracy"] < 0.8)
].copy()

collapsed_representative_small_patterns = (
    collapsed_representative_small_patterns
    .sort_values(
        ["pattern_accuracy", "pattern_n_gold_labels", "pattern_n_words"],
        ascending=[True, False, False]
    )
    .groupby("pattern", group_keys=False)
    .head(3)
)

collapsed_representative_small_patterns.to_csv(
    output_dir / f"{MODEL_NAME}_representative_collapsed_small_patterns.csv",
    index=False
)

collapsed_representative_small_patterns.head(100)

# %%
csk_pairs = collapsed_pairs[
    collapsed_pairs["pattern"] == "C@sk"
].copy()

csk_pairs.to_csv(
    output_dir / f"{MODEL_NAME}_C_at_sk_collapsed_pairs.csv",
    index=False
)

csk_pairs.head(100)

# %%
fisk_pisk = predictions[
    predictions["word"].astype(str).str.casefold().isin(["fisk", "pisk"])
].copy()



fisk_pisk


