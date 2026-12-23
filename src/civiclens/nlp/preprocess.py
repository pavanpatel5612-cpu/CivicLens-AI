"""Text preprocessing for complaints.

This file cleans complaint text before ML.
Clean and consistent text helps the classifier learn better.
"""

import re


def clean_text(text: str) -> str:
    """Clean complaint text with simple, beginner-friendly steps.

    Steps:
    1. Convert to lowercase.
    2. Remove characters that are not letters/numbers/spaces.
    3. Replace extra spaces with a single space.

    Args:
        text: Raw complaint text.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
