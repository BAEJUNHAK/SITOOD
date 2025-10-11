# ID-train으로 PCA/마할라(or GMM) 피팅 → 아티팩트 저장
# fit_id_stats.py
import os, json, argparse
import numpy as np
import torch

from midfeat_ood_core import MidFeatureExtractor, PCAMahalanobis, GMMDensity, KNNScorer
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

def apply_balanced_sampling_smart(paths, samples_per_class=20, seed=0):
    """스마트 클래스 균형 샘플링 - 폴더 구조 자동 감지"""
    import random
    from collections import defaultdict
    
    random.seed(seed)
    
    # 1단계: 클래스 폴더 구조 감지
    class_groups = defaultdict(list)
    has_class_folders = False
    
    for path in paths:
        parent_dir = os.path.basename(os.path.dirname(path))
        # 부모 디렉토리가 의미있는 클래스명인지 확인
        if parent_dir and parent_dir != os.path.basename(os.path.dirname(os.path.dirname(path))):
            class_groups[parent_dir].append(path)
            has_class_folders = True
        else:
            # 플랫 구조인 경우 가상 클래스로 그룹화
            class_groups["all_images"].append(path)
    
    # 2단계: 클래스 폴더 구조에 따른 처리
    if has_class_folders and len(class_groups) > 1:
        # 실제 클래스 폴더가 있는 경우 - 균형 샘플링
        print(f"[INFO] 클래스 폴더 구조 감지 - {len(class_groups)}개 클래스")
        balanced_paths = []
        
        for class_name, class_paths in class_groups.items():
            random.shuffle(class_paths)
            sampled = class_paths[:min(samples_per_class, len(class_paths))]
            balanced_paths.extend(sampled)
            print(f"[INFO] 클래스 '{class_name}': {len(sampled)}/{len(class_paths)} 샘플 선택")
        
        random.shuffle(balanced_paths)
        return balanced_paths
        
    else:
        # 플랫 구조인 경우 - 그냥 무작위 샘플링으로 폴백
        print(f"[INFO] 플랫 구조 감지 - 무작위 샘플링으로 폴백")
        total_samples = samples_per_class * 10  # 적당한 기본값
        if len(paths) <= total_samples:
            random.shuffle(paths)
            return paths
        else:
            random.shuffle(paths)
            return paths[:total_samples]

def load_id_train_tensors(root_path="splits/imagenet_in_k3", max_samples=None, balanced=False, samples_per_class=20):
    """ID 훈련 데이터 로드"""
    # 프로젝트 루트 기준으로 경로 설정
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(project_root, root_path)
    
    paths = scan(full_path)
    
    if balanced:
        # 스마트 균형 샘플링 (구조 자동 감지)
        paths = apply_balanced_sampling_smart(paths, samples_per_class)
    elif max_samples is not None and len(paths) > max_samples:
        # 기존 무작위 샘플링
        import random
        random.seed(0)          # 재현성 보장
        random.shuffle(paths)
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

def save_artifacts(save_dir: str, maha: PCAMahalanobis, gmm: GMMDensity | None, 
                  knn: KNNScorer | None, config: dict):
    os.makedirs(save_dir, exist_ok=True)
    # PCA + Mahalanobis - 모든 필요한 속성 저장
    np.savez(os.path.join(save_dir, "pca_maha.npz"),
             pca_mean=maha.pca.mean_, 
             pca_components=maha.pca.components_, 
             pca_explained_variance=maha.pca.explained_variance_,
             pca_explained_variance_ratio=maha.pca.explained_variance_ratio_,
             pca_singular_values=maha.pca.singular_values_,
             pca_dim=maha.pca.n_components_,
             pca_n_features_in=maha.pca.n_features_in_,
             mu=maha.mu, cov_inv=maha.cov_inv, lambda_reg=config["lambda_reg"],
             use_ledoit_wolf=config.get("use_ledoit_wolf", False))
    
    if gmm is not None:
        np.savez(os.path.join(save_dir, "gmm.npz"),
                 # GMM 파라미터만 저장 (PCA는 공통 사용)
                 weights=gmm.gmm.weights_, means=gmm.gmm.means_, covariances=gmm.gmm.covariances_,
                 n_components=gmm.gmm.n_components, covariance_type=gmm.gmm.covariance_type,
                 reg_covar=gmm.reg_covar)
    
    if knn is not None:
        # KNN 파라미터와 학습 데이터 저장 (PCA는 공통 사용)
        knn_data = {
            'k': knn.k, 'metric': knn.metric, 'use_kth_distance': knn.use_kth_distance
        }
        if hasattr(knn.knn, '_fit_X'):
            knn_data['fit_X'] = knn.knn._fit_X
        np.savez(os.path.join(save_dir, "knn.npz"), **knn_data)
    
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
    ap.add_argument("--use-ledoit-wolf", action="store_true", help="Use Ledoit-Wolf covariance shrinkage")
    ap.add_argument("--use-gmm", action="store_true")
    ap.add_argument("--gmm-k", type=int, default=10)
    ap.add_argument("--gmm-cov", type=str, default="diag", choices=["diag","tied","full","spherical"])
    ap.add_argument("--use-knn", action="store_true", help="Add KNN scorer")
    ap.add_argument("--knn-k", type=int, default=20, help="Number of neighbors for KNN")
    ap.add_argument("--knn-metric", type=str, default="euclidean", choices=["euclidean", "manhattan", "cosine"])
    ap.add_argument("--knn-use-kth", action="store_true", help="Use k-th distance instead of mean distance")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--agg", type=str, default="mean", choices=["mean", "concat"], help="Aggregation method")
    ap.add_argument("--per-sample-noise", action="store_true", help="Use different noise per sample")
    ap.add_argument("--t-list", type=str, default="0.35,0.55")  # 간결한 기본값
    ap.add_argument("--blocks", type=str, default="-4,-2")     # 복수 블록으로 수정
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) SiT/vae 바인딩 (정확 매칭)
    sit_adapter, vae_encode, expect_latent = bind_adapter(device=device)

    # 2) 추출기 설정
    t_list = tuple(float(x) for x in args.t_list.split(","))
    blocks = tuple(int(x) for x in args.blocks.split(","))
    extractor = MidFeatureExtractor(
        sit_adapter=sit_adapter, block_ids=blocks, t_list=t_list,
        expect_latent=expect_latent, device=device, use_amp=True,
        agg=args.agg, per_sample_noise=args.per_sample_noise
    )

    # 3) ID-train 로드 → 피처 추출
    print(f"[INFO] ===== ID 통계 피팅 시작 =====")
    print(f"[INFO] 설정:")
    print(f"[INFO] - PCA 차원: {args.pca_dim}")
    print(f"[INFO] - 정칙화 λ: {args.lambda_reg}")
    print(f"[INFO] - Ledoit-Wolf: {args.use_ledoit_wolf}")
    print(f"[INFO] - Aggregation: {args.agg}")
    print(f"[INFO] - 샘플별 noise: {args.per_sample_noise}")
    print(f"[INFO] - 시간 t: {t_list}")
    print(f"[INFO] - 블록: {blocks}")
    print(f"[INFO] - 배치 크기: {args.batch_size}")
    print(f"[INFO] - 최대 샘플: {args.max_samples}")
    print(f"[INFO] - GMM 사용: {args.use_gmm}")
    print(f"[INFO] - KNN 사용: {args.use_knn}")
    
    ID_train = load_id_train_tensors(root_path=args.id_train_root, max_samples=args.max_samples)
    print(f"[INFO] ID 훈련 데이터 로드 완료: {ID_train.shape}")
    
    print(f"[INFO] ===== 중간 피처 추출 단계 =====")
    F_tr = extractor.extract_dataset(ID_train, encode_vae_mean=vae_encode, batch_size=args.batch_size)  # (N,D)

    print(f"[INFO] ===== PCA + 마할라노비스 학습 단계 =====")
    maha = PCAMahalanobis(pca_dim=args.pca_dim, lambda_reg=args.lambda_reg, 
                         use_ledoit_wolf=args.use_ledoit_wolf).fit(F_tr)

    # 공통 PCA 공간으로 변환 (모든 스코어러가 동일한 공간에서 작동)
    print(f"[INFO] ===== 공통 PCA 공간 변환 =====")
    Xr_normalized = maha.transform(F_tr)  # (N, pca_dim), L2 정규화됨
    print(f"[INFO] 변환된 피처 크기: {Xr_normalized.shape}")

    # 5) (선택) GMM 피팅 (동일한 PCA 공간에서)
    gmm = None
    if args.use_gmm:
        print(f"[INFO] ===== GMM 학습 단계 (공통 PCA 공간) =====")
        gmm = GMMDensity(n_components=args.gmm_k, covariance_type=args.gmm_cov).fit(Xr_normalized)

    # 6) (선택) KNN 피팅 (동일한 PCA 공간에서)
    knn = None
    if args.use_knn:
        print(f"[INFO] ===== KNN 학습 단계 (공통 PCA 공간) =====")
        knn = KNNScorer(k=args.knn_k, metric=args.knn_metric, 
                       use_kth_distance=args.knn_use_kth).fit(Xr_normalized)

    # 7) 저장
    print(f"[INFO] ===== 아티팩트 저장 단계 =====")
    config = dict(
        pca_dim=args.pca_dim, lambda_reg=args.lambda_reg, use_ledoit_wolf=args.use_ledoit_wolf,
        agg=args.agg, per_sample_noise=args.per_sample_noise,
        t_list=t_list, blocks=blocks, expect_latent=expect_latent
    )
    save_artifacts(args.save_dir, maha, gmm, knn, config)
    print(f"[SUCCESS] ===== ID 통계 피팅 완료! =====")
    print(f"[SUCCESS] 아티팩트 저장 위치: {args.save_dir}")
    print(f"[SUCCESS] 저장된 파일:")
    print(f"[SUCCESS] - config.json: 설정 정보")
    print(f"[SUCCESS] - pca_maha.npz: PCA + 마할라노비스 파라미터")
    if gmm is not None:
        print(f"[SUCCESS] - gmm.npz: GMM 파라미터")
    if knn is not None:
        print(f"[SUCCESS] - knn.npz: KNN 파라미터")

if __name__ == "__main__":
    main()
