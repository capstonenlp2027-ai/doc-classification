import os
import re
import unicodedata

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Prefer a project-local nltk_data folder inside backend/.venv when present
_LOCAL_NLTK_DATA = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".venv", "nltk_data")
)
if os.path.isdir(_LOCAL_NLTK_DATA) and _LOCAL_NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _LOCAL_NLTK_DATA)

# Preserve important negations so meaning isn't flipped in BM25/TF-IDF
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "cannot",
    "without",
    "hardly",
    "barely",
    "less",
    "against",
}

# Keep scientific / technical acronyms and hyphenated tokens intact
TOKEN_KEEP_PATTERN = re.compile(r"^[a-z0-9]+(?:[.\-/][a-z0-9]+)*$")

_REQUIRED_CORPORA = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
]

_STOPWORDS_CACHE = None
_LEMMATIZER = None


def ensure_nltk_data():
    """Verify required NLTK corpora exist locally; download quietly if missing."""
    for resource_path, package_name in _REQUIRED_CORPORA:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def _get_nlp_tools():
    global _STOPWORDS_CACHE, _LEMMATIZER
    if _STOPWORDS_CACHE is None or _LEMMATIZER is None:
        ensure_nltk_data()
        english_stops = set(stopwords.words("english"))
        _STOPWORDS_CACHE = english_stops - NEGATION_WORDS
        _LEMMATIZER = WordNetLemmatizer()
    return _STOPWORDS_CACHE, _LEMMATIZER


def preprocess_text(text):
    """Create a cleaned NLTK representation for BM25 keyword search & TF-IDF.

    Important:
      - NEVER overwrite the original readable `content` with this output.
      - Use original readable `content` for E5 embeddings, Groq RAG, and citations.
      - Keeps negations (not, no, never, without) and technical terms (tf-idf, cs.lg,
        e5-small-v2, f1, 3d, etc.).
    """
    if not text or not isinstance(text, str):
        return ""

    stop_words, lemmatizer = _get_nlp_tools()

    # 1. Unicode normalization (NFKC) & whitespace collapse
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # 2. Lowercase conversion
    lowered = normalized.lower()

    # 3. Tokenization (NLTK)
    tokens = word_tokenize(lowered)

    cleaned_tokens = []
    for token in tokens:
        # 4. Strip leading/trailing punctuation while keeping internal hyphens/dots (e.g., tf-idf, cs.lg)
        token = token.strip(".,;:!?\"'()[]{}<>`~@#$%^&*+=|\\")
        if not token:
            continue

        # Keep valid alphanumeric or scientific/hyphenated tokens
        if not TOKEN_KEEP_PATTERN.match(token):
            continue

        # Drop pure punctuation or lone single non-alphanumeric characters
        if len(token) == 1 and not token.isalnum():
            continue

        # 5. Stopword removal (preserving negations)
        if token in stop_words:
            continue

        # 6. Word lemmatization (only on pure alphabetic words to protect codes like "cs.lg" or "tf-idf")
        if token.isalpha():
            lemma = lemmatizer.lemmatize(token)
            # Re-check stopwords after lemmatizing
            if lemma in stop_words:
                continue
            cleaned_tokens.append(lemma)
        else:
            cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)
