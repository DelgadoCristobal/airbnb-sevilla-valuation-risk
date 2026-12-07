"""Standalone multilingual BERT sentiment scoring for Airbnb guest reviews.

Note on preprocessing: Stopwords (conjunctions, articles, negations) are
intentionally preserved. Transformer self-attention relies on full syntactic
context (e.g., 'not bad, but no elevator' reverses polarity if stopwords are
stripped).
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import pipeline

from src.config import DATA_DIR

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"


def clean_review_text(text: object) -> str:
    """Normalize HTML breaks and whitespace without removing syntactic words."""
    cleaned = re.sub(r"<br\s*/?>|[\r\n]+", " ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_device() -> int:
    """Select GPU device index if available, otherwise CPU (-1)."""
    if torch.cuda.is_available():
        return 0
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 0
    return -1


def compute_review_sentiment(
    reviews_path: Path,
    output_path: Path,
    max_reviews_per_listing: int = 10,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Score recent reviews per listing using batched Transformer inference."""
    df_reviews = pd.read_csv(
        reviews_path, usecols=["listing_id", "comments", "date"], low_memory=False
    ).dropna(subset=["listing_id", "comments"])

    df_reviews = df_reviews.sort_values(
        by=["listing_id", "date"], ascending=[True, False]
    )
    df_reviews = df_reviews.groupby("listing_id").head(max_reviews_per_listing).copy()
    df_reviews["comments"] = df_reviews["comments"].apply(clean_review_text)
    df_reviews = df_reviews[df_reviews["comments"].str.len() > 10].copy()

    analyzer = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        truncation=True,
        max_length=512,
        device=resolve_device(),
    )

    texts = df_reviews["comments"].tolist()
    scores: list[float] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="BERT Sentiment"):
        batch = texts[start : start + batch_size]
        results = analyzer(batch)
        for res in results:
            stars = int(res["label"].split()[0])
            scores.append((stars - 1) / 4.0)

    df_reviews["score_sentimiento"] = scores
    df_out = (
        df_reviews.groupby("listing_id", as_index=False)["score_sentimiento"]
        .mean()
    )
    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} listing sentiment scores to {output_path}")
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Airbnb reviews with mBERT.")
    parser.add_argument("--reviews", type=Path, default=DATA_DIR / "reviews.csv")
    parser.add_argument(
        "--output", type=Path, default=DATA_DIR / "reviews_scores_nlp.csv"
    )
    parser.add_argument("--max-per-listing", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    compute_review_sentiment(
        reviews_path=args.reviews,
        output_path=args.output,
        max_reviews_per_listing=args.max_per_listing,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
