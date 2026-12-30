from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from ai_modeling.representations.stopwords import get_stopwords_for_language
from ai_web_crawler.freeze_pilot03 import sha256_file


# Preserves Danish letters (æ, ø, å), internal hyphens (e.g. 'ai-løsninger', 'speech-to-text'),
# and internal apostrophes/contractions (e.g. "doesn't", "ai'ens").
BILINGUAL_TOKEN_RE = re.compile(
    r"[a-zA-ZæøåÆØÅ0-9]+(?:[-'’][a-zA-ZæøåÆØÅ0-9]+)*"
)


def tokenize_bilingual(
    text: str,
    *,
    language: str | None = None,
    remove_stopwords: bool = True,
    min_token_len: int = 2,
) -> list[str]:
    """
    Tokenize a paragraph preserving Danish characters (`æ, ø, å`), hyphens, and contractions,
    applying language-specific stop-word removal (`da` stop-words only for `da`, `en` only for `en`).
    """
    if not text:
        return []
    # Normalize curly apostrophes to straight apostrophe for consistent contractions
    normalized = text.lower().replace("’", "'")
    stopwords = get_stopwords_for_language(language) if remove_stopwords else frozenset()

    tokens: list[str] = []
    for raw_tok in BILINGUAL_TOKEN_RE.findall(normalized):
        tok = raw_tok.strip("-'")
        if len(tok) < min_token_len:
            continue
        # Drop pure numeric tokens (keep alphanumeric like '3d', 'gpt-4', '4o')
        if tok.isdigit():
            continue
        if tok in stopwords:
            continue
        tokens.append(tok)
    return tokens


def preprocess_for_tfidf(text: str, language: str | None = None) -> str:
    """Return space-joined language-cleaned tokens ready for TfidfVectorizer."""
    return " ".join(tokenize_bilingual(text, language=language, remove_stopwords=True))


def _load_jsonl_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_and_save_tfidf(
    data_dir: str | Path = "data/processed/nlp_pilot03_v1",
    output_dir: str | Path = "data/processed/features_pilot03_v1/tfidf",
    *,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    max_features: int | None = None,
    include_pool: bool = True,
) -> dict:
    """
    Fit a bilingual unigram/bigram TF-IDF vectorizer **exclusively on `train_paragraphs.jsonl`**,
    then transform `test_paragraphs.jsonl` (and optionally `paragraph_pool_unlabeled.jsonl`).

    Saves sparse `.npz` matrices, aligned `paragraph_id` JSON lists, fitted vectorizer (`joblib`),
    and a reproducibility manifest with SHA-256 checksums.
    """
    try:
        import joblib
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise ImportError(
            "TF-IDF feature generation requires `scikit-learn`, `scipy`, and `joblib`. "
            "Install them in your venv with: "
            ".\\semp1.1_venv\\Scripts\\python.exe -m pip install scikit-learn scipy joblib"
        ) from exc

    in_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl_rows(in_path / "train_paragraphs.jsonl")
    test_rows = _load_jsonl_rows(in_path / "test_paragraphs.jsonl")

    # Hard leakage guard
    train_cids = {str(r["company_id"]) for r in train_rows}
    test_cids = {str(r["company_id"]) for r in test_rows}
    if train_cids & test_cids:
        raise AssertionError(f"Company leakage detected between train and test: {train_cids & test_cids}")

    train_texts = [preprocess_for_tfidf(r["text"], r.get("language")) for r in train_rows]
    test_texts = [preprocess_for_tfidf(r["text"], r.get("language")) for r in test_rows]

    vectorizer = TfidfVectorizer(
        token_pattern=r"[a-zA-ZæøåÆØÅ0-9]+(?:[-'][a-zA-ZæøåÆØÅ0-9]+)*",
        lowercase=False,  # already lowercased inside preprocess_for_tfidf
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        max_features=max_features,
        dtype=np.float32,
    )

    # Fit EXCLUSIVELY on training split to prevent vocabulary/IDF leakage
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    vec_path = out_path / "tfidf_vectorizer.joblib"
    X_train_path = out_path / "X_train_tfidf.npz"
    X_test_path = out_path / "X_test_tfidf.npz"
    ids_train_path = out_path / "train_paragraph_ids.json"
    ids_test_path = out_path / "test_paragraph_ids.json"

    joblib.dump(vectorizer, vec_path)
    sparse.save_npz(X_train_path, X_train)
    sparse.save_npz(X_test_path, X_test)
    ids_train_path.write_text(
        json.dumps([r["paragraph_id"] for r in train_rows], indent=2), encoding="utf-8"
    )
    ids_test_path.write_text(
        json.dumps([r["paragraph_id"] for r in test_rows], indent=2), encoding="utf-8"
    )

    artifacts = {
        vec_path.name: sha256_file(vec_path),
        X_train_path.name: sha256_file(X_train_path),
        X_test_path.name: sha256_file(X_test_path),
        ids_train_path.name: sha256_file(ids_train_path),
        ids_test_path.name: sha256_file(ids_test_path),
    }

    pool_stats: dict | None = None
    if include_pool:
        pool_rows = _load_jsonl_rows(in_path / "paragraph_pool_unlabeled.jsonl")
        pool_texts: Iterable[str] = (
            preprocess_for_tfidf(r["text"], r.get("language")) for r in pool_rows
        )
        X_pool = vectorizer.transform(pool_texts)
        X_pool_path = out_path / "X_pool_tfidf.npz"
        ids_pool_path = out_path / "pool_paragraph_ids.json"
        sparse.save_npz(X_pool_path, X_pool)
        ids_pool_path.write_text(
            json.dumps([r["paragraph_id"] for r in pool_rows]), encoding="utf-8"
        )
        artifacts[X_pool_path.name] = sha256_file(X_pool_path)
        artifacts[ids_pool_path.name] = sha256_file(ids_pool_path)
        pool_stats = {
            "rows": int(X_pool.shape[0]),
            "nnz": int(X_pool.nnz),
            "density": round(float(X_pool.nnz / max(X_pool.shape[0] * X_pool.shape[1], 1)), 6),
        }

    # Check Danish diacritic preservation in learned vocabulary
    vocab = vectorizer.get_feature_names_out()
    danish_char_terms = sum(1 for t in vocab if any(ch in t for ch in "æøå"))
    hyphen_terms = sum(1 for t in vocab if "-" in t)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "representation": "tfidf",
        "fit_split": "train_only",
        "source_train_sha256": sha256_file(in_path / "train_paragraphs.jsonl"),
        "source_test_sha256": sha256_file(in_path / "test_paragraphs.jsonl"),
        "parameters": {
            "ngram_range": list(ngram_range),
            "min_df": min_df,
            "max_df": max_df,
            "sublinear_tf": sublinear_tf,
            "max_features": max_features,
            "language_specific_stopwords": True,
            "preserves_danish_diacritics_hyphens_contractions": True,
        },
        "stats": {
            "vocab_size": int(len(vocab)),
            "danish_diacritic_terms": int(danish_char_terms),
            "hyphenated_terms": int(hyphen_terms),
            "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "train_nnz": int(X_train.nnz),
            "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
            "test_nnz": int(X_test.nnz),
            "pool": pool_stats,
        },
        "file_sha256": artifacts,
    }
    (out_path / "tfidf_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit bilingual TF-IDF vectorizer on train split only and cache sparse matrices."
    )
    parser.add_argument("--data-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--output-dir", default="data/processed/features_pilot03_v1/tfidf")
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-df", type=float, default=0.95)
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--skip-pool", action="store_true")
    args = parser.parse_args()

    manifest = build_and_save_tfidf(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        min_df=args.min_df,
        max_df=args.max_df,
        max_features=args.max_features,
        include_pool=not args.skip_pool,
    )
    print(json.dumps(manifest["stats"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
