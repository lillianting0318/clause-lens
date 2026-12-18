"""Download and extract CUAD v1 into ./data/.

CUAD v1: The Atticus Project, CC BY 4.0.
Source: https://github.com/TheAtticusProject/cuad
Mirror: https://zenodo.org/records/4595826/files/CUAD_v1.zip
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "CUAD_v1.zip"
EXTRACT_DIR = DATA_DIR / "CUAD_v1"

URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
EXPECTED_TXT_COUNT = 510


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"[download] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def extract(zip_path: Path, out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] {out_dir} already populated")
        return
    print(f"[extract] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir.parent)  # the zip contains a CUAD_v1/ root


def verify(extract_dir: Path) -> None:
    txt_dir = extract_dir / "full_contract_txt"
    json_path = extract_dir / "CUAD_v1.json"

    if not txt_dir.is_dir():
        sys.exit(f"[fail] missing {txt_dir}")
    if not json_path.is_file():
        sys.exit(f"[fail] missing {json_path}")

    txts = sorted(txt_dir.glob("*.txt"))
    print(f"[ok] TXT files: {len(txts)} (expected {EXPECTED_TXT_COUNT})")
    print(f"[ok] JSON: {json_path.name} ({json_path.stat().st_size/1e6:.1f} MB)")

    if len(txts) != EXPECTED_TXT_COUNT:
        print(
            f"[warn] TXT count {len(txts)} != {EXPECTED_TXT_COUNT}. "
            "Inspect the archive; CUAD may have been re-released."
        )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download(URL, ZIP_PATH)
    extract(ZIP_PATH, EXTRACT_DIR)
    verify(EXTRACT_DIR)
    print("[done] CUAD ready at", EXTRACT_DIR)


if __name__ == "__main__":
    main()
