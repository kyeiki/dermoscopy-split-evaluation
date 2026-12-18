# scripts/02_download_isic.py
"""Download ISIC 2018 Task 3 (images + ground truth) with resume support.

Primary source (legacy S3, still live):
    https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_Input.zip      (~2.6 GB)
    https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_GroundTruth.zip (~36 KB)

If the links die: download manually from https://challenge.isic-archive.com/data/#2018
and place both zips in ./data/raw/, then rerun this script (it will only extract).
"""
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "raw"
LOG_PATH = ROOT / "logs" / "download_report.json"

URLS = {
    "images": "https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_Input.zip",
    "groundtruth": "https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task3_Training_GroundTruth.zip",
}
FILES = {
    "images": RAW_DIR / "ISIC2018_Task3_Training_Input.zip",
    "groundtruth": RAW_DIR / "ISIC2018_Task3_Training_GroundTruth.zip",
}


def remote_size(url: str):
    """Content-Length via HEAD (returns None on failure)."""
    try:
        import requests
        r = requests.head(url, timeout=30, allow_redirects=True)
        if r.status_code == 200 and 'Content-Length' in r.headers:
            return int(r.headers['Content-Length'])
    except Exception:
        pass
    return None


def download(url: str, dest: Path):
    """Resume-capable download using curl.exe (fallback: requests stream)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl.exe") or shutil.which("curl"):
        cmd = ["curl", "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
               "-o", str(dest), url]
        print(f"[download] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    else:
        import requests
        mode = 'ab' if dest.exists() else 'wb'
        pos = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        with requests.get(url, stream=True, timeout=60, headers=headers) as r:
            r.raise_for_status()
            with open(dest, mode) as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)


def extract(zip_path: Path, out_dir: Path):
    print(f"[extract] {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    report = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'steps': []}

    for key in ("groundtruth", "images"):
        url, dest = URLS[key], FILES[key]
        step = {'key': key, 'url': url, 'file': str(dest)}

        size = remote_size(url)
        step['remote_size_bytes'] = size
        have = dest.stat().st_size if dest.exists() else 0
        step['local_size_bytes'] = have

        if size is not None and have == size:
            print(f"[skip] {dest.name} already complete ({have/1e6:.1f} MB)")
            step['action'] = 'skipped (complete)'
        elif size is not None and have > size:
            step['action'] = 'error (local larger than remote)'
            report['steps'].append(step)
            continue
        else:
            try:
                t0 = time.time()
                download(url, dest)
                step['action'] = 'downloaded'
                step['seconds'] = round(time.time() - t0, 1)
                step['local_size_bytes'] = dest.stat().st_size
            except Exception as e:
                step['action'] = f'failed: {e}'
                print(f"[FAIL] {key}: {e}")

        # extract if complete
        if step.get('local_size_bytes') == size and size is not None:
            try:
                extract(dest, RAW_DIR)
                step['extracted_to'] = str(RAW_DIR)
            except Exception as e:
                step['extract_error'] = str(e)
        report['steps'].append(step)

    # summary of extracted layout
    layout = {}
    for pattern in ("ISIC2018_Task3_Training_Input", "ISIC2018_Task3_Training_GroundTruth",
                    "*.csv"):
        hits = [str(p.relative_to(ROOT)) for p in RAW_DIR.glob(pattern)][:3]
        layout[pattern] = hits
    report['raw_layout'] = layout
    images_dir = RAW_DIR / "ISIC2018_Task3_Training_Input"
    if images_dir.is_dir():
        n = len(list(images_dir.glob('*.jpg')))
        report['n_images_found'] = n
        print(f"[info] {n} jpg images in {images_dir}")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"report: {LOG_PATH}")


if __name__ == "__main__":
    main()
