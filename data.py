#!/usr/bin/env python3
import argparse
import concurrent.futures as futures
from pathlib import Path
from typing import Dict, Callable

from torchvision import datasets
from torchvision.datasets.utils import download_and_extract_archive
from tqdm import tqdm

# --- 개별 다운로드 러너들 ---

def dl_cifar10(root: Path):
    datasets.CIFAR10(root=str(root), train=True,  download=True)
    datasets.CIFAR10(root=str(root), train=False, download=True)

def dl_cifar100(root: Path):
    datasets.CIFAR100(root=str(root), train=True,  download=True)
    datasets.CIFAR100(root=str(root), train=False, download=True)

def dl_svhn(root: Path, extra: bool = False):
    datasets.SVHN(root=str(root), split="train", download=True)
    datasets.SVHN(root=str(root), split="test",  download=True)
    if extra:
        datasets.SVHN(root=str(root), split="extra", download=True)

def dl_dtd(root: Path):
    # Texture = DTD(Describable Textures Dataset)
    # torchvision이 공식 호스트에서 자동 다운로드/압축해제함
    datasets.DTD(root=str(root), split="train", download=True)
    datasets.DTD(root=str(root), split="val",   download=True)
    datasets.DTD(root=str(root), split="test",  download=True)

DATASETS: Dict[str, Callable[..., None]] = {
    "cifar10":  lambda root: dl_cifar10(root),
    "cifar100": lambda root: dl_cifar100(root),
    "svhn":     lambda root: dl_svhn(root, extra=False),  # extra=True 로 바꾸면 추가 split도 받음
    "dtd":      lambda root: dl_dtd(root),                # texture = dtd 로 매핑
    "texture":  lambda root: dl_dtd(root),                # alias
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/workspace/datasets",
                        help="데이터셋이 저장될 최상위 폴더")
    parser.add_argument("--datasets", nargs="+",
                        default=["cifar10", "cifar100", "svhn", "dtd"],
                        help="받을 데이터셋 리스트 (cifar10 cifar100 svhn dtd/texture)")
    parser.add_argument("--workers", type=int, default=4,
                        help="동시 다운로드 개수")
    parser.add_argument("--svhn-extra", action="store_true",
                        help="SVHN extra split도 함께 받기")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    # SVHN extra 옵션 반영
    if args.svhn_extra:
        DATASETS["svhn"] = lambda r: dl_svhn(r, extra=True)

    # 진행바용 래퍼
    def run(name: str):
        subroot = root / name
        subroot.mkdir(parents=True, exist_ok=True)
        DATASETS[name](subroot)
        return name

    # 존재하지 않는 이름 필터
    targets = []
    for name in args.datasets:
        key = name.lower()
        if key not in DATASETS:
            print(f"[WARN] Unknown dataset: {name} (skip)")
            continue
        targets.append(key)

    # 동시 다운로드
    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        jobs = {ex.submit(run, name): name for name in targets}
        for future in tqdm(futures.as_completed(jobs), total=len(jobs), desc="Downloading"):
            name = jobs[future]
            try:
                _ = future.result()
                print(f"[OK] {name} downloaded to {root / name}")
            except Exception as e:
                print(f"[FAIL] {name}: {e}")

    # 간단한 구조 안내
    print("\n== 저장 경로 요약 ==")
    for name in targets:
        print(f"- {name:8s} -> {root / name}")

if __name__ == "__main__":
    main()
