"""
FAQ Retrieval Chatbot — Best + Simple

What it is:
- A tiny, resume‑ready FAQ chatbot that finds the closest existing FAQ and returns the answer.
- Uses TF‑IDF + cosine similarity (no heavy models needed).
- Includes logging of queries for later analytics.
- Auto‑creates a sample dataset (faqs.csv) if none found.

How to run:
1) Install deps (one time):
   pip install scikit-learn pandas numpy

2) Run the bot (interactive CLI):
   python faq_chatbot.py

3) Optional: pass a custom CSV path with columns [question, answer]
   python faq_chatbot.py --data my_faqs.csv

CSV format (faqs.csv):
question,answer
"What is your return policy?","You can return items within 30 days in original condition."
"How long is shipping?","Standard shipping takes 3–5 business days."
...

Upgrade ideas (later):
- Swap TF‑IDF for sentence embeddings (e.g., sentence-transformers) to improve semantic matching.
- Add a web UI (Streamlit/FastAPI) and analytics dashboard from the logs.
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Data structures
# -----------------------------
@dataclass
class FAQ:
    question: str
    answer: str

# -----------------------------
# Utilities
# -----------------------------
SAMPLE_FAQS = [
    ("What is your return policy?", "You can return items within 30 days if unused and in original packaging."),
    ("How long does shipping take?", "Standard shipping takes 3–5 business days; express is 1–2 days."),
    ("Do you ship internationally?", "Yes, we ship to 50+ countries. Duties/taxes may apply at delivery."),
    ("How can I track my order?", "Use the tracking link sent via email after dispatch to view real-time status."),
    ("Which payment methods do you accept?", "We accept credit/debit cards, UPI, and NetBanking."),
    ("How do I cancel my order?", "Go to Orders > Select order > Cancel within 1 hour of placing the order."),
    ("What if I received a damaged product?", "Please contact support with photos within 48 hours for a replacement/refund."),
]

DEFAULT_DATA_PATH = "faqs.csv"
LOG_PATH = "chat_logs.csv"


def ensure_dataset(path: str) -> pd.DataFrame:
    """Load CSV; if missing, create a small sample file for you."""
    if not os.path.exists(path):
        df = pd.DataFrame(SAMPLE_FAQS, columns=["question", "answer"])
        df.to_csv(path, index=False)
        print(f"[setup] Created sample dataset at {path} with {len(df)} FAQs.")
        return df
    df = pd.read_csv(path)
    required_cols = {"question", "answer"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV must have columns {required_cols}, got {list(df.columns)}")
    # Drop NA and strip
    df = df.dropna(subset=["question", "answer"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    return df


class FAQRetriever:
    def __init__(self, faqs: List[FAQ]):
        self.faqs = faqs
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None,  # keep simple; you can set to 'english' for generic data
            ngram_range=(1, 2),  # unigrams + bigrams often help retrieval
            min_df=1,
        )
        self._fit_matrix()

    def _fit_matrix(self):
        corpus = [f.question for f in self.faqs]
        self.tfidf = self.vectorizer.fit_transform(corpus)

    def refresh(self, faqs: List[FAQ]):
        self.faqs = faqs
        self._fit_matrix()

    def query(self, text: str, top_k: int = 3) -> List[Tuple[int, float]]:
        """Return list of (index, similarity) sorted desc."""
        q_vec = self.vectorizer.transform([text])
        sims = cosine_similarity(q_vec, self.tfidf).ravel()
        idxs = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in idxs]


# -----------------------------
# Logging
# -----------------------------

def log_interaction(user_text: str, best_q: str, best_a: str, score: float, path: str = LOG_PATH):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "timestamp": ts,
        "user_text": user_text,
        "matched_question": best_q,
        "answer": best_a,
        "similarity": round(score, 4),
    }
    exists = os.path.exists(path)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not exists, index=False)


# -----------------------------
# CLI Bot
# -----------------------------

def run_cli(data_path: str, threshold: float = 0.25):
    df = ensure_dataset(data_path)
    faqs = [FAQ(q, a) for q, a in zip(df["question"], df["answer"])]
    retriever = FAQRetriever(faqs)

    print("""
============================
FAQ Retrieval Chatbot (CLI)
============================
Type your question. Type 'exit' to quit.
""")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", ":q", "bye"}:
            print("Bye!")
            break

        results = retriever.query(user_text, top_k=3)
        best_idx, best_score = results[0]
        best = retriever.faqs[best_idx]

        if best_score >= threshold:
            print(f"\nBot (conf {best_score:.2f}): {best.answer}\n")
            log_interaction(user_text, best.question, best.answer, best_score)
        else:
            print("\nBot: I’m not fully sure. Could you rephrase, or check the Help Center?\n")
            # Still log the best guess for analytics
            log_interaction(user_text, best.question, best.answer, best_score)


# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple FAQ Retrieval Chatbot (TF‑IDF + Cosine)")
    parser.add_argument("--data", dest="data", default=DEFAULT_DATA_PATH, help="Path to faqs.csv (question,answer)")
    parser.add_argument("--threshold", dest="threshold", type=float, default=0.25, help="Confidence threshold (0–1)")
    args = parser.parse_args()

    try:
        run_cli(args.data, threshold=args.threshold)
    except Exception as e:
        print(f"[error] {e}")
        sys.exit(1)
