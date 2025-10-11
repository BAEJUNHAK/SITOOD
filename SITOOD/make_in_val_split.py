import os, shutil, random, argparse
from pathlib import Path

IMG_EXTS = {".jpg",".jpeg",".png",".bmp",".webp",".JPEG",".JPG",".PNG"}

def list_images(d: Path):
    return sorted([p for p in d.iterdir() if p.suffix in IMG_EXTS])

def safe_link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    # 1) hardlink 시도(같은 드라이브에서 가장 빠름)
    try:
        os.link(src, dst)
        return "hardlink"
    except Exception:
        pass
    # 2) symlink 시도(Windows는 관리자 권한/개발자모드 필요)
    try:
        os.symlink(src, dst)
        return "symlink"
    except Exception:
        pass
    # 3) copy fallback(느리지만 항상 됨)
    shutil.copy2(src, dst)
    return "copy"

def main():
    ap = argparse.ArgumentParser("Split per-class K_val/K_in from a source ImageNet-like root")
    ap.add_argument("--src_root", required=True, help="e.g., G:\\...\\ILSVRC2012_img_val_subset")
    ap.add_argument("--dst_root", required=True, help="e.g., G:\\...\\splits")
    ap.add_argument("--k_val", type=int, default=2)
    ap.add_argument("--k_in",  type=int, default=3)
    ap.add_argument("--shuffle", action="store_true", help="shuffle files within each class before split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    src_root = Path(args.src_root)
    dst_val = Path(args.dst_root) / f"imagenet_val_k{args.k_val}"
    dst_in  = Path(args.dst_root) / f"imagenet_in_k{args.k_in}"
    dst_val.mkdir(parents=True, exist_ok=True)
    dst_in.mkdir(parents=True, exist_ok=True)

    n_cls = 0; n_val = 0; n_in = 0
    link_mode_counts = {"hardlink":0,"symlink":0,"copy":0}

    for cls_dir in sorted([p for p in src_root.iterdir() if p.is_dir()]):
        imgs = list_images(cls_dir)
        if len(imgs) < args.k_val + args.k_in:
            # 클래스당 5장 미만이면 가능한 만큼만 채움(경고만 출력)
            print(f"[warn] {cls_dir.name}: need {args.k_val+args.k_in}, have {len(imgs)}")
        if args.shuffle:
            random.shuffle(imgs)
        val_imgs = imgs[:args.k_val]
        in_imgs  = imgs[args.k_val:args.k_val+args.k_in]

        # 링크/복사
        for src in val_imgs:
            dst = dst_val / cls_dir.name / src.name
            mode = safe_link(src, dst); link_mode_counts[mode]+=1
        for src in in_imgs:
            dst = dst_in / cls_dir.name / src.name
            mode = safe_link(src, dst); link_mode_counts[mode]+=1

        n_cls += 1; n_val += len(val_imgs); n_in += len(in_imgs)

    print(f"[done] classes={n_cls}, val_files={n_val}, in_files={n_in}")
    print(f"[link modes] {link_mode_counts}")
    print(f"val_root: {dst_val}")
    print(f"in_root : {dst_in}")

if __name__ == "__main__":
    main()
