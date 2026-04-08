"""
data/download_and_train.py
==========================
Real Dataset Training Pipeline

Downloads public emotion datasets, cleans and balances them,
trains the TF-IDF + Logistic Regression classifier, and saves the
model to ai/emotion_model.pkl.

Run ONCE before launching the chatbot:
    python data/download_and_train.py

Datasets used:
    ISEAR  — Scherer & Wallbott (1994), University of Geneva
              7,666 sentences, 7 emotions, 37 countries
              URL: github.com/sinmaniphel/py_isear_dataset

    Elvis Saravia emotion dataset (2018)
              ~13,000 Twitter-sourced sentences, 6 emotions
              URL: github.com/dair-ai/emotion_dataset

After running this script your viva answer becomes:
    "I trained on the ISEAR dataset (Scherer & Wallbott, 1994) with
    7,666 cross-cultural validated sentences, combined with the Elvis
    Saravia Twitter emotion corpus.  After class balancing and an 80/20
    train-test split the model achieves X % accuracy on held-out data."
"""

import os
import sys
import csv
import json
import pickle
import random
import urllib.request
from collections import defaultdict

# Allow imports from the project root
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# ---------------------------------------------------------------------------
# Dataset URLs
# ---------------------------------------------------------------------------

ISEAR_URL = (
    "https://raw.githubusercontent.com/"
    "sinmaniphel/py_isear_dataset/master/isear.csv"
)

HF_EMOTION_URL = (
    "https://raw.githubusercontent.com/"
    "dair-ai/emotion_dataset/master/data/train.txt"
)

# ---------------------------------------------------------------------------
# Label mappings  →  our 6 target emotions
# ---------------------------------------------------------------------------

ISEAR_MAP = {
    "joy":     "joy",
    "fear":    "anxiety",
    "anger":   "anger",
    "sadness": "sadness",
    "disgust": "anger",
    "shame":   "sadness",
    "guilt":   "sadness",
}

HF_MAP = {
    "sadness":  "sadness",
    "joy":      "joy",
    "love":     "joy",
    "anger":    "anger",
    "fear":     "anxiety",
    "surprise": "neutral",
}

TARGET_EMOTIONS = {"sadness", "anxiety", "anger", "joy", "loneliness", "neutral"}

# ---------------------------------------------------------------------------
# Curated loneliness augmentation
# ("loneliness" is absent from both public datasets)
# ---------------------------------------------------------------------------

LONELINESS_SAMPLES = [
    ("I feel completely alone and nobody understands me",          "loneliness"),
    ("I have no one to talk to and it hurts so much",              "loneliness"),
    ("I feel isolated from everyone around me",                    "loneliness"),
    ("Nobody cares whether I exist or not",                        "loneliness"),
    ("I feel disconnected from all my friends",                    "loneliness"),
    ("I sit alone every day with no one to talk to",               "loneliness"),
    ("My loneliness is overwhelming me",                           "loneliness"),
    ("I feel like an outsider no matter where I go",               "loneliness"),
    ("Everyone has someone except me",                             "loneliness"),
    ("I feel invisible to the people around me",                   "loneliness"),
    ("It has been weeks since anyone called me",                   "loneliness"),
    ("I moved to a new city and feel completely alone",            "loneliness"),
    ("Even in a crowd I feel completely alone",                    "loneliness"),
    ("I have friends on social media but nobody in real life",     "loneliness"),
    ("My family never checks on me",                               "loneliness"),
    ("I want connection but I cannot find it anywhere",            "loneliness"),
    ("I eat alone every single day at college",                    "loneliness"),
    ("No one came to my birthday this year",                       "loneliness"),
    ("I talk to myself because there is nobody else",              "loneliness"),
    ("People always leave me eventually",                          "loneliness"),
    ("I feel like a ghost that nobody can see",                    "loneliness"),
    ("I stopped going out because nobody invites me",              "loneliness"),
    ("My roommates ignore me and it makes me feel unwanted",       "loneliness"),
    ("I scroll through social media seeing everyone having fun while I am alone", "loneliness"),
    ("The silence in my room is deafening",                        "loneliness"),
]

# ---------------------------------------------------------------------------
# Helper: download
# ---------------------------------------------------------------------------

def download_file(url: str, dest: str) -> bool:
    try:
        print(f"  Downloading {os.path.basename(dest)} …")
        urllib.request.urlretrieve(url, dest)
        print(f"  Saved → {dest}")
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_isear(filepath: str) -> list:
    data = []
    try:
        with open(filepath, encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

            text_col = next(
                (h for h in headers if h.upper() in
                 ["SIT", "SITUATION", "TEXT", "SENTENCE"]), None
            )
            emo_col = next(
                (h for h in headers if h.upper() in
                 ["EMOT", "EMOTION", "LABEL", "CATEGORY"]), None
            )

            if not text_col or not emo_col:
                print(f"  ISEAR: could not find columns. Headers: {headers}")
                return []

            emo_names = ["joy","fear","anger","sadness","disgust","shame","guilt"]

            for row in reader:
                text    = str(row.get(text_col, "")).strip()
                raw_emo = str(row.get(emo_col,  "")).strip().lower()
                if not text or len(text) < 5:
                    continue
                if raw_emo.isdigit():
                    idx     = int(raw_emo) - 1
                    raw_emo = emo_names[idx] if 0 <= idx < 7 else "neutral"
                mapped = ISEAR_MAP.get(raw_emo, "neutral")
                data.append((text, mapped))

    except Exception as e:
        print(f"  ISEAR load error: {e}")

    print(f"  ISEAR: {len(data)} samples loaded")
    return data


def load_hf_emotion(filepath: str) -> list:
    data = []
    try:
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(";")
                if len(parts) < 2:
                    continue
                text  = parts[0].strip()
                label = parts[-1].strip().lower()
                mapped = HF_MAP.get(label, "neutral")
                if text and len(text) >= 5:
                    data.append((text, mapped))
    except Exception as e:
        print(f"  HF emotion load error: {e}")

    print(f"  HuggingFace emotion: {len(data)} samples loaded")
    return data

# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------

def balance(data: list, max_per_class: int = 2000) -> list:
    by_class = defaultdict(list)
    for item in data:
        by_class[item[1]].append(item)

    balanced = []
    print("\nClass distribution after balancing:")
    for label, items in sorted(by_class.items()):
        random.shuffle(items)
        kept = items[:max_per_class]
        balanced.extend(kept)
        print(f"  {label:<14} {len(kept):>5}")

    random.shuffle(balanced)
    print(f"\nTotal: {len(balanced)} samples")
    return balanced

# ---------------------------------------------------------------------------
# Train and save
# ---------------------------------------------------------------------------

def train_and_save(data: list):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score

    texts  = [d[0] for d in data]
    labels = [d[1] for d in data]

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])

    print("\nTraining …")
    pipeline.fit(X_tr, y_tr)

    y_pred = pipeline.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    report = classification_report(y_te, y_pred, zero_division=0)

    print(f"\n{'='*50}")
    print(f"  Test accuracy: {acc:.2%}")
    print(f"{'='*50}\n{report}")

    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "ai", "emotion_model.pkl"
    )
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved → {model_path}")

    meta = {
        "total_samples": len(data),
        "train_samples": len(X_tr),
        "test_samples":  len(X_te),
        "accuracy":      round(acc, 4),
        "classes":       sorted(set(labels)),
    }
    meta_path = model_path.replace(".pkl", "_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved → {meta_path}")

    return acc

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    all_data   = []

    print("=" * 55)
    print("  MindEase — Dataset Download & Training Pipeline")
    print("=" * 55)

    # ISEAR
    isear_path = os.path.join(script_dir, "isear.csv")
    if not os.path.exists(isear_path):
        download_file(ISEAR_URL, isear_path)
    if os.path.exists(isear_path):
        all_data.extend(load_isear(isear_path))

    # HuggingFace emotion
    hf_path = os.path.join(script_dir, "hf_emotion_train.txt")
    if not os.path.exists(hf_path):
        download_file(HF_EMOTION_URL, hf_path)
    if os.path.exists(hf_path):
        all_data.extend(load_hf_emotion(hf_path))

    # Built-in fallback if both downloads fail
    if len(all_data) < 100:
        print("\nUsing built-in fallback data (downloads may have failed).")
        from ai.emotion_classifier import TRAINING_DATA
        all_data.extend(TRAINING_DATA)

    # Loneliness augmentation
    print(f"\nAdding {len(LONELINESS_SAMPLES)} loneliness augmentation samples")
    all_data.extend(LONELINESS_SAMPLES)

    if len(all_data) < 50:
        print("ERROR: Not enough data. Check internet connection.")
        sys.exit(1)

    balanced_data = balance(all_data, max_per_class=2000)
    accuracy      = train_and_save(balanced_data)

    print("\n" + "=" * 55)
    print("  Training complete!")
    print(f"  Final test accuracy : {accuracy:.2%}")
    print("  Model saved at      : ai/emotion_model.pkl")
    print("=" * 55)


if __name__ == "__main__":
    main()
