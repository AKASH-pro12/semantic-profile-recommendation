"""Download and verify runtime ML artifacts using artifact_manifest.json.

Supports:
  - Offline verification (--verify-only)
  - Idempotent skip when local files already match SHA-256 checksums
  - Optional Hugging Face Hub download when HF_HUB_REPO_ID is configured
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(BASE_DIR, "artifact_manifest.json")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path=MANIFEST_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sanitize(text, secret):
    if secret:
        return str(text).replace(secret, "[REDACTED]")
    return str(text)


def ensure_artifacts(artifacts_dir=None, verify_only=False, manifest_path=MANIFEST_PATH):
    target_dir = artifacts_dir or os.getenv("ARTIFACTS_DIR") or os.path.join(BASE_DIR, "artifacts")
    manifest = load_manifest(manifest_path)
    items = manifest.get("artifacts", [])

    if not items:
        raise ValueError(f"No artifacts listed in manifest: {manifest_path}")

    missing_or_invalid = []
    for item in items:
        filename = item["filename"]
        expected_sha = item["sha256"]
        dest = os.path.join(target_dir, filename)
        if os.path.isfile(dest) and sha256_file(dest) == expected_sha:
            print(f"[OK] {filename} verified.")
        else:
            status = "checksum mismatch" if os.path.isfile(dest) else "missing"
            print(f"[MISSING/INVALID] {filename} ({status})")
            missing_or_invalid.append(item)

    if not missing_or_invalid:
        print(f"All {len(items)} artifacts verified in {target_dir}.")
        return 0

    if verify_only:
        print(
            f"Verification failed: {len(missing_or_invalid)} artifact(s) missing or invalid in {target_dir}.",
            file=sys.stderr,
        )
        return 1

    repo_id = (os.getenv("HF_HUB_REPO_ID") or "").strip()
    if not repo_id:
        print(
            "ERROR: Required runtime artifacts are missing or invalid and HF_HUB_REPO_ID is not set.\n"
            f"Target directory: {target_dir}\n"
            "Fix: Either mount/copy verified artifacts into ARTIFACTS_DIR, run "
            "'python scripts/optimize_artifacts.py' locally, or set HF_HUB_REPO_ID "
            "(and HF_TOKEN if private) to download from Hugging Face Hub.",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "ERROR: huggingface-hub is required to download artifacts from Hugging Face Hub.",
            file=sys.stderr,
        )
        return 1

    repo_type = (os.getenv("HF_HUB_REPO_TYPE") or "dataset").strip()
    revision = (os.getenv("HF_HUB_REVISION") or "main").strip()
    token = (os.getenv("HF_TOKEN") or "").strip() or None

    os.makedirs(target_dir, exist_ok=True)
    for item in missing_or_invalid:
        filename = item["filename"]
        expected_sha = item["sha256"]
        dest = os.path.join(target_dir, filename)
        tmp_dest = f"{dest}.tmp"

        print(f"Downloading {filename} from Hugging Face Hub ({repo_id}, type={repo_type}, rev={revision})...")
        try:
            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                revision=revision,
                token=token,
            )
            shutil.copy2(cached_path, tmp_dest)
            actual_sha = sha256_file(tmp_dest)
            if actual_sha != expected_sha:
                os.remove(tmp_dest)
                print(
                    f"ERROR: SHA-256 verification failed for downloaded {filename} "
                    f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...).",
                    file=sys.stderr,
                )
                return 1
            os.replace(tmp_dest, dest)
            print(f"[DOWNLOADED & VERIFIED] {filename}")
        except Exception as exc:
            if os.path.exists(tmp_dest):
                os.remove(tmp_dest)
            print(
                f"ERROR: Failed to download {filename}: {type(exc).__name__}: {sanitize(exc, token)}",
                file=sys.stderr,
            )
            return 1

    print(f"All {len(items)} artifacts are ready in {target_dir}.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Download and verify runtime artifacts.")
    parser.add_argument("--artifacts-dir", default=None, help="Override ARTIFACTS_DIR.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify local files; do not download.")
    args = parser.parse_args()
    raise SystemExit(ensure_artifacts(artifacts_dir=args.artifacts_dir, verify_only=args.verify_only))


if __name__ == "__main__":
    main()
