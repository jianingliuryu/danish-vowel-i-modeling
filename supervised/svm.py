# %%
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)



# %%
data_path = Path("final_labeled_dataset.csv")
df = pd.read_csv(data_path)

df = df.dropna(subset=["word", "i_index", "gold_label"]).copy()

df["word"] = df["word"].astype(str)
df["gold_label"] = df["gold_label"].astype(str)

# group by word, so the same word will not appear in both train and test
df["group_word"] = df["word"].str.casefold()

df.shape

# %%
def make_marked_word(row):
    word = str(row["word"])
    i_index = int(row["i_index"])

    return word[:i_index] + "<TARGET_I>" + word[i_index + 1:]


def make_local_context(row, window=3):
    word = str(row["word"])
    i_index = int(row["i_index"])

    left = word[max(0, i_index - window):i_index]
    right = word[i_index + 1:i_index + 1 + window]

    return left + "<TARGET_I>" + right

def add_spelling_features(df):
    df = df.copy()

    df["marked_word"] = df.apply(make_marked_word, axis=1)
    df["local_context_3"] = df.apply(lambda row: make_local_context(row, window=3), axis=1)
    
    return df
df = add_spelling_features(df)

df[["word", "marked_word", "local_context_3", "gold_label"]].head()


# %% [markdown]
# ### Count Vectorizer + Whole Word

# %%
FEATURE_COLUMN = "marked_word"

VECTORIZER = "count"


# %%
X = df[FEATURE_COLUMN].fillna("").astype(str).to_numpy()
y = df["gold_label"].to_numpy()
groups = df["group_word"].to_numpy()

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_results = []
all_true = []
all_pred = []

# %%
for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):

    if VECTORIZER == "count":
        vectorizer = CountVectorizer(
            analyzer="char",
            ngram_range=(2, 4)
        )
    else:
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4)
        )

    model = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", LinearSVC(
            class_weight="balanced",
            max_iter=20000
        ))
    ])

    model.fit(X[train_idx], y[train_idx])

    pred = model.predict(X[test_idx])

    acc = accuracy_score(y[test_idx], pred)
    macro_f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y[test_idx], pred, average="weighted", zero_division=0)

    fold_results.append({
        "fold": fold,
        "n_train_rows": len(train_idx),
        "n_test_rows": len(test_idx),
        "n_train_words": len(set(groups[train_idx])),
        "n_test_words": len(set(groups[test_idx])),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

    all_true.extend(y[test_idx])
    all_pred.extend(pred)

    print(f"Fold {fold}")
    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)
    print()

# %%
cv_results = pd.DataFrame(fold_results)
cv_results

# %%
print("Mean accuracy:", cv_results["accuracy"].mean())
print("Mean macro F1:", cv_results["macro_f1"].mean())
print("Mean weighted F1:", cv_results["weighted_f1"].mean())

print()
print("Overall classification report:")
print(classification_report(
    all_true,
    all_pred,
    digits=3,
    zero_division=0
))

# %% [markdown]
# ### Count Vectorizer + local context 3

# %%
def run_svm_cross_validation(df, feature_column, vectorizer_type, model_name):
    X = df[feature_column].fillna("").astype(str).to_numpy()
    y = df["gold_label"].astype(str).to_numpy()
    groups = df["group_word"].to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    fold_results = []
    all_true = []
    all_pred = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):

        if vectorizer_type == "count":
            vectorizer = CountVectorizer(
                analyzer="char",
                ngram_range=(2, 4)
            )
        elif vectorizer_type == "tfidf":
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4)
            )
        else:
            raise ValueError("vectorizer_type must be 'count' or 'tfidf'")

        model = Pipeline([
            ("vectorizer", vectorizer),
            ("classifier", LinearSVC(
                class_weight="balanced",
                max_iter=20000
            ))
        ])

        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])

        acc = accuracy_score(y[test_idx], pred)
        macro_f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y[test_idx], pred, average="weighted", zero_division=0)

        fold_results.append({
            "model": model_name,
            "fold": fold,
            "feature_column": feature_column,
            "vectorizer": vectorizer_type,
            "n_train_rows": len(train_idx),
            "n_test_rows": len(test_idx),
            "n_train_words": len(set(groups[train_idx])),
            "n_test_words": len(set(groups[test_idx])),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1
        })

        all_true.extend(y[test_idx])
        all_pred.extend(pred)

        print(f"{model_name} | Fold {fold}")
        print("Accuracy:", acc)
        print("Macro F1:", macro_f1)
        print("Weighted F1:", weighted_f1)
        print()

    results = pd.DataFrame(fold_results)

    print("=" * 60)
    print(model_name)
    print("Mean accuracy:", results["accuracy"].mean())
    print("Mean macro F1:", results["macro_f1"].mean())
    print("Mean weighted F1:", results["weighted_f1"].mean())

    print()
    print("Overall classification report:")
    print(classification_report(
        all_true,
        all_pred,
        digits=3,
        zero_division=0
    ))

    return results, all_true, all_pred

# %%
results_local_count, true_local_count, pred_local_count = run_svm_cross_validation(
    df=df,
    feature_column="local_context_3",
    vectorizer_type="count",
    model_name="SVM local context + count"
)

# %%
results_whole_count, true_whole_count, pred_whole_count = run_svm_cross_validation(
    df=df,
    feature_column="marked_word",
    vectorizer_type="count",
    model_name="SVM whole word + count"
)

# %% [markdown]
# ### TF-IDF + Whole Word

# %%
results_whole_tfidf, true_whole_tfidf, pred_whole_tfidf = run_svm_cross_validation(
    df=df,
    feature_column="marked_word",
    vectorizer_type="tfidf",
    model_name="SVM whole word + TF-IDF"
)

# %% [markdown]
# ### TF-IDF + local context 3

# %%
results_local_tfidf, true_local_tfidf, pred_local_tfidf = run_svm_cross_validation(
    df=df,
    feature_column="local_context_3",
    vectorizer_type="tfidf",
    model_name="SVM local context + TF-IDF"
)

# %% [markdown]
# ### Results

# %%
all_cv_results = pd.concat([
    results_whole_count,
    results_whole_tfidf,
    results_local_count,
    results_local_tfidf
], ignore_index=True)

all_cv_results

# %%
summary_results = (
    all_cv_results
    .groupby("model")
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
        mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"),
        mean_weighted_f1=("weighted_f1", "mean"),
        std_weighted_f1=("weighted_f1", "std")
    )
    .reset_index()
)

summary_results


