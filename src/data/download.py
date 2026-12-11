"""Verify the Hugging Face file listing, then download PEMS04 with huggingface_hub (no token).

Raw files are stored unchanged under data/raw/<repo layout>. They are NOT redistributed
by this project (data/ is git-ignored). Source: Hugging Face dataset Davidham3/pems-stsgcn
(a re-packaging of the PEMS04 benchmark from the STSGCN paper, originally collected by
Caltrans PeMS).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.utils.config import load_config, resolve


def list_remote_files(repo_id: str, repo_type: str = "dataset") -> list[dict]:
    """Return [{path, size}] for every file in the repo (uses the public API, no token)."""
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        items = api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True, token=False)
        return [{"path": it.path, "size": getattr(it, "size", None)} for it in items
                if it.__class__.__name__ == "RepoFile"]
    except Exception:
        # fallback: plain listing without sizes
        return [{"path": p, "size": None}
                for p in api.list_repo_files(repo_id, repo_type=repo_type, token=False)]


def verify_expected_files(remote: list[dict], expected: list[str]) -> list[str]:
    names = {f["path"] for f in remote}
    missing = [e for e in expected if e not in names]
    if missing:
        raise FileNotFoundError(
            f"Expected files not found on the Hub: {missing}. Available: {sorted(names)}"
        )
    return expected


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(cfg: dict | None = None, force: bool = False) -> dict:
    from huggingface_hub import hf_hub_download

    cfg = cfg or load_config()
    ds = cfg["dataset"]
    raw_dir = resolve(cfg, "raw")
    remote = list_remote_files(ds["repo_id"], ds["repo_type"])
    subset_files = [f for f in remote if f["path"].startswith(ds["subset"] + "/")]
    verify_expected_files(remote, ds["files"])
    names = {f["path"] for f in remote}
    optional = ds.get("optional_files", [])
    missing_optional = [o for o in optional if o not in names]
    wanted = list(ds["files"]) + [o for o in optional if o in names]
    wanted += [p for p in ds.get("provenance_files", []) if p in names]

    local = {}
    for rel in wanted:
        target = raw_dir / rel
        if target.exists() and not force:
            local[rel] = str(target)
            continue
        p = hf_hub_download(
            repo_id=ds["repo_id"], repo_type=ds["repo_type"], filename=rel,
            local_dir=str(raw_dir), token=False,
        )
        local[rel] = p

    manifest = {
        "repo_id": ds["repo_id"],
        "subset": ds["subset"],
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "remote_files_in_repo": len(remote),
        "remote_all_files": remote,
        "remote_subset_files": subset_files,
        "optional_files_missing_on_hub": missing_optional,
        "downloaded": {k: {"path": f"{cfg['paths']['raw']}/{k}",
                           "bytes": (raw_dir / k).stat().st_size,
                           "sha256": _sha256(raw_dir / k)} for k in local},
    }
    with open(raw_dir / "download_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


if __name__ == "__main__":
    print(json.dumps(download(), indent=2))
