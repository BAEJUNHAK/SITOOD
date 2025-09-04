# ID-train으로 PCA/마할라(or GMM) 피팅 → 아티팩트 저장
# fit_id_stats.py
import os, json, argparse
import numpy as np
import torch

from midfeat_ood_core import MidFeatureExtractor, PCAMahalanobis, GMMDensity
from sit_binding import bind_adapter

# ------------------------------
# 실제 데이터 로더 (quick_vnorm_probe.py와 동일한 방식)
# ------------------------------
import os
from PIL import Image
from torchvision import transforms

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG"}

def scan(root):
    """디렉토리에서 이미지 파일들을 스캔"""
    paths = []
    if not os.path.exists(root):
        print(f"[WARNING] 경로가 존재하지 않습니다: {root}")
        return paths
    for dp, _, fs in os.walk(root):
        for f in fs:
            if os.path.splitext(f)[1] in EXTS:
                paths.append(os.path.join(dp, f))
    return sorted(paths)

def load_img(path, size=256):
    """이미지 로드 및 전처리 (quick_vnorm_probe.py와 동일)"""
    img = Image.open(path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    x = tf(img) * 2 - 1  # [-1,1] 정규화
    return x

def load_id_train_tensors(root_path="splits/imagenet_in_k3", max_samples=None):
    """ID 훈련 데이터 로드"""
    # 프로젝트 루트 기준으로 경로 설정
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(project_root, root_path)
    
    paths = scan(full_path)
    if max_samples is not None:
        paths = paths[:max_samples]
    
    print(f"[INFO] Loading {len(paths)} ID training images from {full_path}")
    
    if len(paths) == 0:
        raise RuntimeError(f"ID 훈련 이미지를 찾을 수 없습니다: {full_path}")
    
    images = []
    for path in paths:
        try:
            img = load_img(path, size=256)
            images.append(img)
        except Exception as e:
            print(f"[WARNING] 이미지 로드 실패: {path} - {e}")
    
    if len(images) == 0:
        raise RuntimeError("로드된 이미지가 없습니다.")
    
    return torch.stack(images, dim=0)

def save_artifacts(save_dir: str, maha: PCAMahalanobis, gmm: GMMDensity | None, config: dict):
    os.makedirs(save_dir, exist_ok=True)
    # PCA
    np.savez(os.path.join(save_dir, "pca_maha.npz"),
             pca_mean=maha.pca.mean_, pca_components=maha.pca.components_, pca_dim=maha.pca.n_components_,
             mu=maha.mu, cov_inv=maha.cov_inv, lambda_reg=config["lambda_reg"])
    if gmm is not None:
        np.savez(os.path.join(save_dir, "gmm.npz"),
                 weights=gmm.gmm.weights_, means=gmm.gmm.means_, covariances=gmm.gmm.covariances_,
                 n_components=gmm.gmm.n_components, covariance_type=gmm.gmm.covariance_type)
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", type=str, default="./artifacts")
    ap.add_argument("--id-train-root", type=str, default="splits/imagenet_in_k3", 
                    help="ID 훈련 데이터 경로")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="최대 샘플 수 (None이면 전체 사용)")
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--lambda-reg", type=float, default=1e-3)
    ap.add_argument("--use-gmm", action="store_true")
    ap.add_argument("--gmm-k", type=int, default=10)
    ap.add_argument("--gmm-cov", type=str, default="diag", choices=["diag","tied","full","spherical"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--t-list", type=str, default="0.35,0.55")  # csv
    ap.add_argument("--blocks", type=str, default="-4")          # csv (e.g., "-6,-4,-2")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) SiT/vae 바인딩 (정확 매칭)
    sit_adapter, vae_encode, expect_latent = bind_adapter(device=device)

    # 2) 추출기 설정
    t_list = tuple(float(x) for x in args.t_list.split(","))
    blocks = tuple(int(x) for x in args.blocks.split(","))
    extractor = MidFeatureExtractor(
        sit_adapter=sit_adapter, block_ids=blocks, t_list=t_list,
        expect_latent=expect_latent, device=device, use_amp=True
    )

    # 3) ID-train 로드 → 피처 추출
    ID_train = load_id_train_tensors(root_path=args.id_train_root, max_samples=args.max_samples)
    print(f"[INFO] ID 훈련 데이터 로드 완료: {ID_train.shape}")
    F_tr = extractor.extract_dataset(ID_train, encode_vae_mean=vae_encode, batch_size=args.batch_size)  # (N,D)

    # 4) PCA+마할라 피팅
    maha = PCAMahalanobis(pca_dim=args.pca_dim, lambda_reg=args.lambda_reg).fit(F_tr)

    # 5) (선택) GMM 피팅
    gmm = None
    if args.use_gmm:
        gmm = GMMDensity(maha.pca, n_components=args.gmm_k, covariance_type=args.gmm_cov).fit(F_tr)

    # 6) 저장
    config = dict(pca_dim=args.pca_dim, lambda_reg=args.lambda_reg,
                  t_list=t_list, blocks=blocks, expect_latent=expect_latent)
    save_artifacts(args.save_dir, maha, gmm, config)
    print(f"[OK] Saved artifacts to {args.save_dir}")

if __name__ == "__main__":
    main()
