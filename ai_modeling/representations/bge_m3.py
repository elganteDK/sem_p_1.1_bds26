from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ai_web_crawler.freeze_pilot03 import sha256_file


DEFAULT_MODEL_NAME = "BAAI/bge-m3"


def _load_jsonl_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def detect_compute_device(preferred: str = "auto") -> str:
    """Select GPU (`cuda` / `mps`) if available, otherwise fall back cleanly to `cpu`."""
    if preferred != "auto":
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _load_bge_m3_model(model_name: str, device: str, max_seq_length: int):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "BGE-M3 dense embeddings require `torch` and `sentence-transformers`. "
            "Install them in your venv with:\n"
            "  .\\semp1.1_venv\\Scripts\\python.exe -m pip install torch sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    return model


def _encode_texts(
    model,
    texts: list[str],
    *,
    batch_size: int,
    normalize_embeddings: bool = True,
    show_progress_bar: bool = True,
) -> np.ndarray:
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    return np.asarray(emb, dtype=np.float32)


def _encode_pool_with_checkpoints(
    model,
    pool_rows: list[dict],
    out_path: Path,
    *,
    batch_size: int,
    chunk_size: int = 2000,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """
    Encode the full unlabeled pool in resumable `.npy` chunks so long CPU runs
    can safely resume without losing progress.
    """
    ckpt_dir = out_path / "_pool_chunks"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[np.ndarray] = []
    total = len(pool_rows)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        ckpt_file = ckpt_dir / f"chunk_{start:06d}_{end:06d}.npy"
        if ckpt_file.exists():
            arr = np.load(ckpt_file)
            if arr.shape[0] == (end - start):
                print(f"[bge-m3] Resuming cached chunk {start}:{end} ({arr.shape})")
                chunks.append(arr)
                continue
        texts = [r["text"] for r in pool_rows[start:end]]
        print(f"[bge-m3] Encoding pool chunk {start}:{end} / {total} (batch_size={batch_size})...")
        arr = _encode_texts(
            model,
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=True,
        )
        np.save(ckpt_file, arr)
        chunks.append(arr)

    return np.vstack(chunks).astype(np.float32)


def build_and_save_bge_m3(
    data_dir: str | Path = "data/processed/nlp_pilot03_v1",
    output_dir: str | Path = "data/processed/features_pilot03_v1/bge_m3",
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "auto",
    batch_size: int = 16,
    max_seq_length: int = 512,
    normalize_embeddings: bool = True,
    include_pool: bool = False,
    chunk_size: int = 2000,
) -> dict:
    """
    Compute and cache L2-normalized dense embeddings using `BAAI/bge-m3`.

    Encodes `train_paragraphs.jsonl` and `test_paragraphs.jsonl` by default; pass
    `include_pool=True` (`--include-pool`) to encode the full 34k unlabeled pool
    in resumable chunks (recommended on GPU).
    """
    in_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_device = detect_compute_device(device)
    train_rows = _load_jsonl_rows(in_path / "train_paragraphs.jsonl")
    test_rows = _load_jsonl_rows(in_path / "test_paragraphs.jsonl")

    # Hard leakage guard
    train_cids = {str(r["company_id"]) for r in train_rows}
    test_cids = {str(r["company_id"]) for r in test_rows}
    if train_cids & test_cids:
        raise AssertionError(f"Company leakage detected between train and test: {train_cids & test_cids}")

    print(f"[bge-m3] Loading {model_name} on device='{resolved_device}' (max_seq_length={max_seq_length})...")
    model = _load_bge_m3_model(model_name, resolved_device, max_seq_length)

    print(f"[bge-m3] Encoding train ({len(train_rows)} paragraphs)...")
    X_train = _encode_texts(
        model,
        [r["text"] for r in train_rows],
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )
    print(f"[bge-m3] Encoding test ({len(test_rows)} paragraphs)...")
    X_test = _encode_texts(
        model,
        [r["text"] for r in test_rows],
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )

    X_train_path = out_path / "X_train_bge_m3.npy"
    X_test_path = out_path / "X_test_bge_m3.npy"
    ids_train_path = out_path / "train_paragraph_ids.json"
    ids_test_path = out_path / "test_paragraph_ids.json"

    np.save(X_train_path, X_train)
    np.save(X_test_path, X_test)
    ids_train_path.write_text(
        json.dumps([r["paragraph_id"] for r in train_rows], indent=2), encoding="utf-8"
    )
    ids_test_path.write_text(
        json.dumps([r["paragraph_id"] for r in test_rows], indent=2), encoding="utf-8"
    )

    artifacts = {
        X_train_path.name: sha256_file(X_train_path),
        X_test_path.name: sha256_file(X_test_path),
        ids_train_path.name: sha256_file(ids_train_path),
        ids_test_path.name: sha256_file(ids_test_path),
    }

    pool_shape: list[int] | None = None
    if include_pool:
        pool_rows = _load_jsonl_rows(in_path / "paragraph_pool_unlabeled.jsonl")
        X_pool = _encode_pool_with_checkpoints(
            model,
            pool_rows,
            out_path,
            batch_size=batch_size,
            chunk_size=chunk_size,
            normalize_embeddings=normalize_embeddings,
        )
        X_pool_path = out_path / "X_pool_bge_m3.npy"
        ids_pool_path = out_path / "pool_paragraph_ids.json"
        np.save(X_pool_path, X_pool)
        ids_pool_path.write_text(
            json.dumps([r["paragraph_id"] for r in pool_rows]), encoding="utf-8"
        )
        artifacts[X_pool_path.name] = sha256_file(X_pool_path)
        artifacts[ids_pool_path.name] = sha256_file(ids_pool_path)
        pool_shape = [int(X_pool.shape[0]), int(X_pool.shape[1])]

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "representation": "bge_m3",
        "model_name": model_name,
        "device_used": resolved_device,
        "source_train_sha256": sha256_file(in_path / "train_paragraphs.jsonl"),
        "source_test_sha256": sha256_file(in_path / "test_paragraphs.jsonl"),
        "parameters": {
            "batch_size": batch_size,
            "max_seq_length": max_seq_length,
            "normalize_embeddings": normalize_embeddings,
            "include_pool": include_pool,
        },
        "stats": {
            "embedding_dim": int(X_train.shape[1]),
            "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
            "pool_shape": pool_shape,
            "dtype": str(X_train.dtype),
        },
        "file_sha256": artifacts,
    }
    (out_path / "bge_m3_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute and cache BGE-M3 dense embeddings for train/test (and optionally full pool)."
    )
    parser.add_argument("--data-dir", default="data/processed/nlp_pilot03_v1")
    parser.add_argument("--output-dir", default="data/processed/features_pilot03_v1/bge_m3")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument(
        "--include-pool",
        action="store_true",
        help="Also encode all unlabeled pool paragraphs in resumable chunks (best on GPU).",
    )
    parser.add_argument("--chunk-size", type=int, default=2000)
    args = parser.parse_args()

    manifest = build_and_save_bge_m3(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        include_pool=args.include_pool,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(manifest["stats"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
