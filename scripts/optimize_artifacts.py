"""Build optimized deployment artifacts without modifying original data/ files.

Creates:
  - artifacts/clean_users.csv                 (exact copy of data/clean_users.csv)
  - artifacts/random_forest_model.pkl         (exact copy of data/random_forest_model.pkl)
  - artifacts/user_embeddings_dedup_f16.npz   (49,343 unique float16 embeddings + int32 row map)
  - artifact_manifest.json                    (sizes, SHA-256 checksums, optimization metadata)
"""

import hashlib
import json
import os
import shutil
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MANIFEST_PATH = os.path.join(BASE_DIR, "artifact_manifest.json")

ORIG_USERS = os.path.join(DATA_DIR, "clean_users.csv")
ORIG_EMBEDDINGS = os.path.join(DATA_DIR, "user_embeddings.npy")
ORIG_MODEL = os.path.join(DATA_DIR, "random_forest_model.pkl")

OPT_USERS = os.path.join(ARTIFACTS_DIR, "clean_users.csv")
OPT_EMBEDDINGS = os.path.join(ARTIFACTS_DIR, "user_embeddings_dedup_f16.npz")
OPT_MODEL = os.path.join(ARTIFACTS_DIR, "random_forest_model.pkl")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_artifacts():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    for required in (ORIG_USERS, ORIG_EMBEDDINGS, ORIG_MODEL):
        if not os.path.isfile(required):
            raise FileNotFoundError(f"Missing source artifact: {required}")

    print("Loading original clean_users.csv and user_embeddings.npy...")
    df = pd.read_csv(ORIG_USERS)
    emb32 = np.load(ORIG_EMBEDDINGS)

    if len(df) != emb32.shape[0]:
        raise ValueError(
            f"Row count mismatch: clean_users has {len(df)}, embeddings has {emb32.shape[0]}"
        )

    # Deduplicate by exact Clean_Interests text and cast to float16
    unique_interests, first_idx, inverse_idx = np.unique(
        df["Clean_Interests"].astype(str).to_numpy(),
        return_index=True,
        return_inverse=True,
    )
    dedup_f16 = emb32[first_idx].astype(np.float16)
    row_to_unique = inverse_idx.astype(np.int32)

    # Validate reconstruction parity BEFORE finalizing
    recon = dedup_f16[row_to_unique].astype(np.float32)
    max_elem_diff = float(np.max(np.abs(emb32 - recon)))
    if max_elem_diff > 1e-3:
        raise ValueError(
            f"Float16 deduplication exceeded tolerance (max_elem_diff={max_elem_diff:.6e})"
        )

    print(
        f"Deduplicated {emb32.shape[0]:,} rows -> {len(unique_interests):,} unique float16 vectors "
        f"(max elementwise diff={max_elem_diff:.6e})"
    )

    # Compare uncompressed vs compressed .npz quickly (save uncompressed for instant load + test compressed size)
    temp_compressed = os.path.join(ARTIFACTS_DIR, "_tmp_compressed.npz")
    np.savez(OPT_EMBEDDINGS, embeddings=dedup_f16, row_to_unique=row_to_unique)
    np.savez_compressed(temp_compressed, embeddings=dedup_f16, row_to_unique=row_to_unique)
    uncomp_size = os.path.getsize(OPT_EMBEDDINGS)
    comp_size = os.path.getsize(temp_compressed)
    print(f"NPZ size — uncompressed: {uncomp_size:,} bytes | compressed: {comp_size:,} bytes")
    if comp_size < uncomp_size * 0.90:
        os.replace(temp_compressed, OPT_EMBEDDINGS)
        chosen_compression = "zlib_compressed"
    else:
        os.remove(temp_compressed)
        chosen_compression = "uncompressed"

    # Copy unmodified CSV and RF model into artifacts/ (originals stay untouched in data/)
    shutil.copy2(ORIG_USERS, OPT_USERS)
    shutil.copy2(ORIG_MODEL, OPT_MODEL)

    # Build manifest
    manifest = {
        "schema_version": 1,
        "embedding_optimization": {
            "method": "deduplicated_by_clean_interests_float16",
            "original_shape": list(emb32.shape),
            "original_dtype": str(emb32.dtype),
            "original_bytes": os.path.getsize(ORIG_EMBEDDINGS),
            "original_sha256": sha256_file(ORIG_EMBEDDINGS),
            "optimized_shape": list(dedup_f16.shape),
            "optimized_dtype": str(dedup_f16.dtype),
            "row_map_dtype": str(row_to_unique.dtype),
            "npz_storage": chosen_compression,
            "max_elementwise_diff": max_elem_diff,
        },
        "artifacts": [
            {
                "filename": "clean_users.csv",
                "size_bytes": os.path.getsize(OPT_USERS),
                "sha256": sha256_file(OPT_USERS),
            },
            {
                "filename": "random_forest_model.pkl",
                "size_bytes": os.path.getsize(OPT_MODEL),
                "sha256": sha256_file(OPT_MODEL),
            },
            {
                "filename": "user_embeddings_dedup_f16.npz",
                "size_bytes": os.path.getsize(OPT_EMBEDDINGS),
                "sha256": sha256_file(OPT_EMBEDDINGS),
            },
        ],
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    total_opt = sum(item["size_bytes"] for item in manifest["artifacts"])
    total_orig = (
        os.path.getsize(ORIG_USERS)
        + os.path.getsize(ORIG_MODEL)
        + os.path.getsize(ORIG_EMBEDDINGS)
    )
    print(f"Total runtime artifacts — original: {total_orig:,} bytes | optimized: {total_opt:,} bytes ({(1 - total_opt/total_orig)*100:.1f}% reduction)")
    print(f"Saved manifest to {MANIFEST_PATH}")


if __name__ == "__main__":
    build_artifacts()
