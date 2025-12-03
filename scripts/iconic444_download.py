#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import hashlib
import time
import zipfile
import requests
from tqdm import tqdm
import shutil

from dataclasses import dataclass
from typing import Optional


# ===============================================================================================================================
# Data structures
# ===============================================================================================================================


@dataclass(frozen=True)
class Shard:
    sha256: str
    bytes: int
    category: str
    group: str
    cls: str
    file_count: int
    filenames_sha256: str


# ===============================================================================================================================
# Helpers
# ===============================================================================================================================


def default_cache_dir() -> Path:
    xgd = os.getenv("XDG_CACHE_HOME")
    if xgd is not None:
        return Path(xgd) / "iconic444"
    else:
        return Path.home() / ".cache" / "iconic444"


def http_get_text(url: str, timeout: int = 30) -> str:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text


def http_get_json(url: str, timeout: int = 30) -> dict:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def join_url(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts if p)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def folder_filelist_info(path: Path) -> tuple[int, int]:
    names = [p.name for p in path.iterdir() if p.is_file() and not p.name.startswith(".")]
    names.sort()

    joined = ("\n".join(names)).encode("utf-8")
    return len(names), hashlib.sha256(joined).hexdigest()


# ===============================================================================================================================
# Metadata loading
# ===============================================================================================================================


def resolve_version(meta: dict, version: str | None) -> tuple[str, dict]:
    versions = {k: v for k, v in meta.items() if k != "latest"}
    latest = meta.get("latest")

    if not versions:
        raise ValueError("No dataset versions found in meta.json")

    if version is None:
        if latest is None:
            raise ValueError("No latest version specified in meta.json")
        version = latest

    if version not in versions:
        raise ValueError(f"Requested version '{version}' not found in available versions: {list(versions.keys())}")

    return version, versions[version]


def load_manifest(manifest_url: str) -> list[Shard]:
    text = http_get_text(manifest_url)
    reader = csv.DictReader(text.splitlines())

    required = {"sha256", "bytes", "category", "group", "class"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Manifest missing required fields: {required - set(reader.fieldnames or [])}")

    shards: list[Shard] = []
    for row in reader:
        shard = Shard(
            sha256=row["sha256"].lower(),
            bytes=int(row["bytes"]),
            category=row["category"],
            group=row["group"],
            cls=row["class"],
            file_count=int(row["file_count"]),
            filenames_sha256=row["filenames_sha256"].lower(),
        )
        shards.append(shard)

    if not shards:
        raise ValueError("No shards found: Manifest is empty")

    return shards, text


# ============================================================
# Extraction index
# ============================================================


def load_extracted_index(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        blobs = obj.get("extracted_blobs", [])
        return set(str(x).lower() for x in blobs)
    except Exception:
        return set()


def save_extracted_index_atomic(path: Path, version: str, extracted: set[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"version": version, "extracted_blobs": sorted(extracted)},
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def class_dir(dataset_root: Path, shard: Shard) -> Path:
    return dataset_root / "data" / shard.category / shard.group / shard.cls


def extracted_dir_info(class_dir_path: Path) -> tuple[int, str]:
    rels = []
    for p in class_dir_path.rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            rels.append(p.relative_to(class_dir_path).as_posix())

    rels.sort()
    joined = ("\n".join(rels) + "\n").encode("utf-8")
    return len(rels), hashlib.sha256(joined).hexdigest()


def class_dir_ok(dataset_root: Path, shard: Shard, validate: bool) -> bool:
    d = class_dir(dataset_root, shard)
    if not d.exists() or not d.is_dir():
        return False

    cnt, namehash = extracted_dir_info(d)

    if cnt != shard.file_count:
        return False

    if validate and namehash != shard.filenames_sha256:
        return False

    return True


def purge_class_dir(dataset_root: Path, shard: Shard) -> None:
    d = class_dir(dataset_root, shard)
    if d.exists():
        shutil.rmtree(d)


# ===============================================================================================================================
# Download and extraction
# ===============================================================================================================================


def download_blob(
    blob_url: str,
    expected_sha: str,
    dst: Path,
    expected_bytes: int,
    retries: int = 5,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() and dst.stat().st_size > 0:
        if sha256_file(dst) == expected_sha:
            return dst
        dst.unlink()

    tmp = dst.with_suffix(".part")
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            resume_from = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={resume_from}-"} if resume_from > 0 else {}

            # request without following redirects
            r = requests.get(
                blob_url,
                stream=True,
                timeout=120,
                headers=headers,
                allow_redirects=False,
            )

            # manual redirect handling (keeps credentials)
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location")
                if not loc:
                    raise RuntimeError("Redirect without Location header")
                r.close()
                r = requests.get(
                    loc,
                    stream=True,
                    timeout=120,
                    headers=headers,
                    allow_redirects=False,
                )

            r.raise_for_status()

            mode = "ab" if resume_from > 0 else "wb"
            with open(tmp, mode) as f, tqdm(
                total=expected_bytes if expected_bytes > 0 else None,
                initial=resume_from,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))

            r.close()
            tmp.replace(dst)

            if sha256_file(dst) != expected_sha:
                raise ValueError("SHA256 mismatch after download")

            return dst

        except Exception as e:
            last_error = e
            print(f"Attempt {attempt} failed: {e}. Retrying...")
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"Failed downloading {blob_url}") from last_error


def extract_blob(zip_path: Path, shard: Shard, dataset_root: Path) -> None:
    target = dataset_root / "data" / shard.category / shard.group / shard.cls
    target.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target)


def build_index_txt(dataset_root: Path, meta_dir: Path, version: str) -> None:
    out = meta_dir / f"index_{version}.txt"
    tmp = out.with_suffix(".tmp")

    # Load manifest to get class order
    manifest = meta_dir / f"manifest_{version}.csv"
    if not manifest.exists():
        raise RuntimeError("Manifest not found; cannot build index")

    classes = []
    with manifest.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            full = f"{r['category']}/{r['group']}/{r['class']}"
            classes.append(full)

    classes = sorted(set(classes))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    data_dir = dataset_root / "data"
    with tmp.open("w", encoding="utf-8") as w:
        w.write("# ICONIC-444 index\n")
        w.write(f"# version {version}\n")
        w.write("# columns: rel_path category group class target\n")

        for full in classes:
            category, group, cls = full.split("/", 2)
            class_dir = data_dir / category / group / cls
            if not class_dir.exists():
                continue

            target = class_to_idx[full]
            for p in sorted(class_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".png":
                    rel = p.relative_to(dataset_root).as_posix()
                    w.write(f"{rel} {category} {group} {cls} {target}\n")

    tmp.replace(out)


# ===============================================================================================================================
# Main
# ===============================================================================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and prepare the ICONIC-444 dataset")
    ap.add_argument("--dataset-root", type=Path, required=True, help="Dataset output root")
    ap.add_argument("--cache-root", type=Path, default=None, help="Optional cache root")
    ap.add_argument("--meta-url", default="https://iconic444.kestrel-eye.com/meta.json")
    ap.add_argument("--version", default=None, help="Dataset version (default: latest)")
    ap.add_argument("--cleanup-blobs", action="store_true", help="Delete blobs after extraction")
    ap.add_argument("--force", action="store_true", help="Ignore completion marker and re-run")
    ap.add_argument(
        "--validate",
        action="store_true",
        help="Stronger verification: checks filenames_sha256.",
    )
    args = ap.parse_args()

    dataset_root = args.dataset_root / "iconic444"
    meta_out = dataset_root / "meta"
    cache_root = args.cache_root or default_cache_dir()
    cache_blobs = cache_root / "blobs"

    meta = http_get_json(args.meta_url)
    version, cfg = resolve_version(meta, args.version)

    # version-mixing protection
    meta_out.mkdir(parents=True, exist_ok=True)
    version_file = meta_out / "VERSION.txt"
    if version_file.exists() and not args.force:
        existing = version_file.read_text(encoding="utf-8").strip()
        if existing and existing != version:
            raise RuntimeError(
                f"Dataset-root already contains ICONIC-444 version {existing}, "
                f"but you requested version {version}.\n\n"
                f"Refusing to mix versions in the same directory.\n"
                f"Use a different --dataset-root or pass --force to overwrite."
            )

    # if already complete and not forcing, exit early
    complete_marker = meta_out / f"COMPLETE_{version}.txt"
    if complete_marker.exists() and not args.force and not args.validate:
        print(f"ICONIC-444 v{version} already prepared at {dataset_root}")
        print("Nothing to do.")
        return

    # config
    base_url = cfg["base_url"]
    blobs_sub = cfg["blobs"]
    manifest_name = cfg["manifest"]
    readme_name = cfg.get("readme")
    license_name = cfg.get("license")

    manifest_url = join_url(base_url, manifest_name)
    blobs_base = join_url(base_url, blobs_sub)

    dataset_root.mkdir(parents=True, exist_ok=True)
    cache_blobs.mkdir(parents=True, exist_ok=True)

    # store meta snapshot
    (meta_out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    version_file.write_text(version + "\n", encoding="utf-8")
    (meta_out / "META_URL.txt").write_text(args.meta_url + "\n", encoding="utf-8")

    # README + LICENSE inside dataset folder
    if readme_name:
        (dataset_root / readme_name).write_text(http_get_text(join_url(base_url, readme_name)), encoding="utf-8")
    if license_name:
        (dataset_root / license_name).write_text(http_get_text(join_url(base_url, license_name)), encoding="utf-8")

    shards, manifest_text = load_manifest(manifest_url)
    (meta_out / manifest_name).write_text(manifest_text, encoding="utf-8")

    extracted_index = meta_out / f"extracted_{version}.json"
    extracted = load_extracted_index(extracted_index)

    print(f"ICONIC-444 v{version}: {len(shards)} blobs")
    print(f"Cache directory: {cache_root}")
    if args.validate:
        print(f"Validate mode: ON (will purge and re-extract invalid class folders)")

    with tqdm(total=len(shards), desc="Blobs", unit="zip") as overall:
        for s in shards:
            overall.set_postfix_str(f"{s.category}/{s.group}/{s.cls}", refresh=True)

            already = s.sha256 in extracted
            ok = True

            if already:
                ok = class_dir_ok(dataset_root, s, validate=args.validate)

            if already and ok:
                overall.update(1)
                continue

            if already and not ok:
                purge_class_dir(dataset_root, s)
                extracted.discard(s.sha256)
                save_extracted_index_atomic(extracted_index, version, extracted)

            # Download (if needed) and extract
            zip_name = f"{s.category}_{s.group}_{s.cls}_{s.sha256}.zip"
            blob_url = join_url(blobs_base, zip_name)
            cache_path = cache_blobs / zip_name

            zip_path = download_blob(blob_url, s.sha256, cache_path, s.bytes)
            extract_blob(zip_path, s, dataset_root)

            # Mark extracted and persist immediately (crash-safe progress)
            extracted.add(s.sha256)
            save_extracted_index_atomic(extracted_index, version, extracted)

            if args.cleanup_blobs:
                try:
                    zip_path.unlink()
                except Exception:
                    pass

            overall.update(1)

    complete_marker.write_text(
        f"ICONIC-444 version {version} prepared successfully\n",
        encoding="utf-8",
    )
    build_index_txt(dataset_root, meta_out, version)
    print(f"\nDataset ready at:\n  {dataset_root}")


if __name__ == "__main__":
    main()
