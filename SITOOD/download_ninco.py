# download_ninco.py
import os, tarfile, hashlib, argparse, sys, json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from tqdm import tqdm
import csv
try:
    import gdown  # optional for Google Drive fallback
except Exception:
    gdown = None

ZENODO_URL = "https://zenodo.org/record/8013288/files/NINCO_all.tar.gz"
ZENODO_MD5 = "b9ffae324363cd900a81ce3c367cd834"
# From NINCO GitHub (Google Drive tar.gz) — will use only if Zenodo fails.
GDRIVE_FILE_ID = "1lR9ncSCyLH6uVb4jzfZtMRPg1YMiYQGt"

def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download_with_progress(url, dst):
    req = Request(url, headers={"User-Agent":"Mozilla/5.0"})
    with urlopen(req) as r:
        total = int(r.headers.get("Content-Length", "0"))
        with open(dst, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="download") as pbar:
            while True:
                chunk = r.read(1024*1024)
                if not chunk: break
                f.write(chunk); pbar.update(len(chunk))

def extract_tgz(tgz_path, out_dir):
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(out_dir)

def find_ninco_root(root):
    # Expect: <root>/NINCO/{NINCO_OOD_classes, NINCO_OOD_unit_tests, NINCO_popular_datasets_subsamples}
    candidate = Path(root) / "NINCO"
    if candidate.exists():
        return candidate
    # Some archives already unpack into NINCO/
    for p in Path(root).glob("**/NINCO"):
        return p
    return None

def write_csv_from_dir(img_root, out_csv):
    paths = []
    for clsdir in sorted(Path(img_root).glob("*")):
        if clsdir.is_dir():
            for img in sorted(clsdir.glob("*")):
                if img.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"}:
                    paths.append([str(img.resolve()), clsdir.name])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path","label"])
        w.writerows(paths)
    return len(paths)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", type=str, required=True, help="Where to place/download NINCO_all.tar.gz and extract.")
    ap.add_argument("--make_csv", action="store_true", help="Also make CSVs for OOD classes/unit-tests/popular-subsamples.")
    args = ap.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    tar_path = dst / "NINCO_all.tar.gz"

    # 1) try Zenodo
    need_download = True
    if tar_path.exists():
        if md5sum(tar_path) == ZENODO_MD5:
            need_download = False

    if need_download:
        print("[NINCO] Try Zenodo ...")
        try:
            download_with_progress(ZENODO_URL, tar_path)
            if md5sum(tar_path) != ZENODO_MD5:
                raise RuntimeError("MD5 mismatch after Zenodo download.")
            print("[NINCO] Zenodo download OK.")
        except Exception as e:
            print(f"[NINCO] Zenodo failed: {e}")
            if gdown is None:
                print("[NINCO] gdown not installed; cannot fallback to Google Drive.")
                sys.exit(1)
            print("[NINCO] Fallback to Google Drive ...")
            gdown.download(id=GDRIVE_FILE_ID, output=str(tar_path), quiet=False)

    # 2) extract
    print("[NINCO] Extract .tar.gz ...")
    extract_tgz(tar_path, dst)

    # 3) find NINCO/ root
    ninco_root = find_ninco_root(dst)
    if ninco_root is None:
        print("[NINCO] ERROR: cannot locate 'NINCO' folder after extraction.")
        sys.exit(1)

    # 4) report structure
    subdirs = ["NINCO_OOD_classes", "NINCO_OOD_unit_tests", "NINCO_popular_datasets_subsamples"]
    info = {"root": str(ninco_root), "found": []}
    for sd in subdirs:
        p = ninco_root / sd
        info["found"].append({"name": sd, "exists": p.exists(), "path": str(p)})
    print(json.dumps(info, indent=2, ensure_ascii=False))

    # 5) optional CSVs
    if args.make_csv:
        made = {}
        for sd in subdirs:
            p = ninco_root / sd
            if p.exists():
                out_csv = dst / f"{sd}.csv"
                n = write_csv_from_dir(p, out_csv)
                made[sd] = {"csv": str(out_csv), "num_images": n}
        print(json.dumps({"csvs": made}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
