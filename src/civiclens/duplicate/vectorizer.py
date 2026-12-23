"""Text vectorizer for duplicate detection.

This file converts complaint text into numbers using TF-IDF.
These vectors are used to measure similarity between complaints.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from civiclens.nlp.preprocess import clean_text


def build_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer for complaint similarity.

    We reuse the same basic text cleaning idea (lowercase, remove symbols)
    to keep preprocessing consistent and easy to understand.
    """
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=1,
    )


def vectorize_texts(texts: list[str]):
    """Convert a list of texts into TF-IDF vectors.

    Returns:
        vectorizer: fitted TfidfVectorizer
        matrix: TF-IDF matrix (rows = texts, columns = terms)
    """
    vectorizer = build_vectorizer()
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix
