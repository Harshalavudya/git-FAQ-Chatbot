"""
FAQ → ChatGPT Bridge (Self-contained)
- TF-IDF retrieves top-k FAQ Q&A pairs
- LLM (OpenAI) composes a natural answer strictly from that context
- No dependencies on faq_chatbot.py to avoid import/version mismatches
"""

import os
from typing import List, Tuple

import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI

# ---------------------------
# Config
# ---------------------------
MODEL = "gpt-4o-mini"   # use "gpt-4o" if you want higher quality
DATA_PATH = "faqs.csv"  # dataset file

# ---------------------------
# Sample data (used if faqs.csv missing)
# ---------------------------
SAMPLE_FAQS = [
    ("What is your return policy?", "You can return items within 30 days if unused and in original packaging."),
    ("How long does shipping take?", "Standard shipping takes 3–5 business days; express is 1–2 days."),
    ("Do you ship internationally?", "Yes, we ship to 50+ countries. Duties/taxes may apply at delivery."),
    ("How can I track my order?", "Use the tracking link sent via email after dispatch to view status."),
    ("Which payment methods do you accept?", "We accept credit/debit cards, UPI, and NetBanking."),
    ("How do I cancel my order?", "Go to Orders → select order → Cancel within 1 hour of placing."),
    ("What if I received a damaged product?", "Contact support with photos within 48 hours for replacement/refund."),
]

# ---------------------------
# Data loading
# ---------------------------
def ensure_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        df = pd.DataFrame(SAMPLE_FAQS, columns=["question", "answer"])
        df.to_csv(path, index=False)
        print(f"[setup] Created sample dataset at {path}")
        return df
    df = pd.read_csv(path)
    # basic clean
    df = df.dropna(subset=["question", "answer"]).copy()
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    return df

# ---------------------------
# Simple TF-IDF retriever
# ---------------------------
class FAQRetriever:
    def __init__(self, df: pd.DataFrame):
        self.questions = df["question"].tolist()
        self.answers = df["answer"].tolist()
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def topk(self, query: str, k: int = 3) -> List[Tuple[str, str, float]]:
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix).ravel()
        order = np.argsort(-sims)[:k]
        return [(self.questions[i], self.answers[i], float(sims[i])) for i in order]

# ---------------------------
# LLM helper
# ---------------------------
def llm_answer(user_question: str, context_pairs: List[Tuple[str, str]]) -> str:
    """
    Compose an answer ONLY from provided context_pairs (list of (Q, A)).
    If info is missing, say you don't have it in the FAQs.
    """
    if not context_pairs:
        return "I don’t have that information in my current FAQs."

    context = []
    for i, (q, a) in enumerate(context_pairs, 1):
        context.append(f"Q{i}: {q}\nA{i}: {a}")
    context_text = "\n\n".join(context)

    system_msg = (
        "You are a helpful support assistant. "
        "Answer ONLY using the FAQ context provided. "
        "If the info isn’t present, say: "
        "“I don’t have that information in my current FAQs.” "
        "Keep answers brief, friendly, and actionable."
    )

    prompt = (
        f"FAQ CONTEXT (authoritative):\n{context_text}\n\n"
        f"USER QUESTION:\n{user_question}\n\n"
        f"Write the best possible answer based ONLY on the context."
    )

    # Load API key and call OpenAI
    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    resp = client.responses.create(
        model=MODEL,
        input=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.output_text

def answer_with_retrieval(user_question: str, k: int = 3) -> str:
    df = ensure_dataset(DATA_PATH)
    retriever = FAQRetriever(df)
    top = retriever.topk(user_question, k=k)
    context_pairs = [(q, a) for (q, a, _s) in top]
    return llm_answer(user_question, context_pairs)

# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    print("Type your question (or 'exit'):")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        try:
            reply = answer_with_retrieval(q, k=3)
            print("Bot:", reply, "\n")
        except Exception as e:
            print("[error]", e)
