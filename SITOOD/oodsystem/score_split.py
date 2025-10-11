# ID-test/OOD-test 스코어링 및 성능 리포트
# score_split.py
# 저장한 아티팩트를 로드해서 ID-test/OOD-test를 스코어링하고 지표를 출력합니다.
import os, json, argparse
import numpy as np
import torch

from midfeat_ood_core import MidFeatureExtractor, PCAMahalanobis, GMMDensity, \
                              calibrate_threshold_quantile, compute_ood_metrics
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

def load_tensor_dataset(root_path, max_samples=None, balanced=False, samples_per_class=20):
    """일반적인 텐서 데이터셋 로드 함수"""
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
    
    print(f"[INFO] Loading {len(paths)} images from {full_path}")
    
    if len(paths) == 0:
        print(f"[WARNING] 이미지를 찾을 수 없습니다: {full_path}")
        return torch.empty(0, 3, 256, 256)
    
    images = []
    for path in paths:
        try:
            img = load_img(path, size=256)
            images.append(img)
        except Exception as e:
            print(f"[WARNING] 이미지 로드 실패: {path} - {e}")
    
    if len(images) == 0:
        print(f"[WARNING] 로드된 이미지가 없습니다: {full_path}")
        return torch.empty(0, 3, 256, 256)
    
    return torch.stack(images, dim=0)

def load_id_val_tensors(root_path="splits/imagenet_val_k2", max_samples=None):
    """ID 검증 데이터 로드"""
    return load_tensor_dataset(root_path, max_samples)

def load_id_test_tensors(root_path="splits/imagenet_in_k3", max_samples=None):
    """ID 테스트 데이터 로드 (여기서는 in_k3을 테스트로 사용)"""
    return load_tensor_dataset(root_path, max_samples)

def load_ood_test_tensors(root_path="ninco_data/NINCO/NINCO_OOD_classes", max_samples=None, balanced=False, samples_per_class=20):
    """OOD 테스트 데이터 로드"""
    return load_tensor_dataset(root_path, max_samples, balanced, samples_per_class)

def load_artifacts(load_dir: str):
    print(f"[INFO] 아티팩트 로드 중: {load_dir}")
    
    with open(os.path.join(load_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    print(f"[INFO] 설정 로드 완료: {cfg}")
    
    pca_maha = np.load(os.path.join(load_dir, "pca_maha.npz"))
    print(f"[INFO] PCA+마할라노비스 파라미터 로드 완료")
    
    # PCAMahalanobis 인스턴스 생성
    maha = PCAMahalanobis(pca_dim=int(pca_maha["pca_dim"]), lambda_reg=float(cfg["lambda_reg"]))
    
    # PCA 객체 직접 생성 및 복원
    from sklearn.decomposition import PCA
    maha.pca = PCA(n_components=int(pca_maha["pca_dim"]))
    
    # 기본 속성들 복원
    maha.pca.components_ = pca_maha["pca_components"]
    maha.pca.mean_ = pca_maha["pca_mean"]
    maha.pca.n_features_in_ = int(pca_maha.get("pca_n_features_in", maha.pca.components_.shape[1]))
    maha.pca.n_components_ = int(pca_maha["pca_dim"])
    
    # sklearn이 요구하는 추가 속성들 복원
    if "pca_explained_variance" in pca_maha:
        maha.pca.explained_variance_ = pca_maha["pca_explained_variance"]
    else:
        # 없으면 기본값으로 설정
        maha.pca.explained_variance_ = np.ones(maha.pca.n_components_)
    
    if "pca_explained_variance_ratio" in pca_maha:
        maha.pca.explained_variance_ratio_ = pca_maha["pca_explained_variance_ratio"]
    else:
        # 없으면 기본값으로 설정
        maha.pca.explained_variance_ratio_ = np.ones(maha.pca.n_components_) / maha.pca.n_components_
    
    if "pca_singular_values" in pca_maha:
        maha.pca.singular_values_ = pca_maha["pca_singular_values"]
    else:
        # 없으면 기본값으로 설정
        maha.pca.singular_values_ = np.sqrt(maha.pca.explained_variance_)
    
    # 마할라노비스 파라미터 복원
    maha.mu = pca_maha["mu"]
    maha.cov_inv = pca_maha["cov_inv"]
    
    print(f"[INFO] PCA 복원 완료 - 차원: {maha.pca.n_components_}, 입력 피처: {maha.pca.n_features_in_}")
    print(f"[INFO] 마할라노비스 파라미터 복원 완료 - μ: {maha.mu.shape}, Σ⁻¹: {maha.cov_inv.shape}")
    
    # GMM (optional)
    gmm = None
    gmm_path = os.path.join(load_dir, "gmm.npz")
    if os.path.exists(gmm_path):
        print(f"[INFO] GMM 파일 발견, 하지만 현재 버전에서는 마할라노비스만 사용")
        gmm = None
    
    return maha, cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default="./artifacts")
    ap.add_argument("--id-val-root", type=str, default="splits/imagenet_val_k2",
                    help="ID 검증 데이터 경로")
    ap.add_argument("--id-test-root", type=str, default="splits/imagenet_in_k3",
                    help="ID 테스트 데이터 경로")
    ap.add_argument("--ood-test-root", type=str, default="ninco_data/NINCO/NINCO_OOD_classes",
                    help="OOD 테스트 데이터 경로")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="최대 샘플 수 (None이면 전체 사용)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--target-fpr", type=float, default=0.05)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 아티팩트 로드
    maha, cfg = load_artifacts(args.artifacts)

    # 2) SiT/vae 바인딩
    sit_adapter, vae_encode, expect_latent = bind_adapter(device=device)

    # 3) 추출기 (아티팩트와 동일 설정)
    extractor = MidFeatureExtractor(
        sit_adapter=sit_adapter,
        block_ids=tuple(cfg["blocks"]),
        t_list=tuple(cfg["t_list"]),
        expect_latent=bool(cfg["expect_latent"]),
        device=device,
        use_amp=True
    )

    # 4) 데이터 로드 → 피처 추출 → 점수
    print(f"[INFO] ===== OOD 탐지 평가 시작 =====")
    print(f"[INFO] 데이터 로드 중...")
    
    ID_val  = load_id_val_tensors(root_path=args.id_val_root, max_samples=args.max_samples)
    ID_test = load_id_test_tensors(root_path=args.id_test_root, max_samples=args.max_samples)
    OOD     = load_ood_test_tensors(root_path=args.ood_test_root, max_samples=args.max_samples, balanced=True, samples_per_class=20)
    
    print(f"[INFO] 데이터 로드 완료:")
    print(f"[INFO] - ID 검증: {ID_val.shape}")
    print(f"[INFO] - ID 테스트: {ID_test.shape}")
    print(f"[INFO] - OOD 테스트: {OOD.shape}")

    if ID_val.shape[0] == 0 or ID_test.shape[0] == 0 or OOD.shape[0] == 0:
        print("[ERROR] 일부 데이터셋이 비어있습니다. 경로를 확인해주세요.")
        return

    print(f"[INFO] ===== 중간 피처 추출 단계 =====")
    print(f"[INFO] ID 검증 데이터 피처 추출 중...")
    F_val  = extractor.extract_dataset(ID_val,  encode_vae_mean=vae_encode, batch_size=args.batch_size)
    
    print(f"[INFO] ID 테스트 데이터 피처 추출 중...")
    F_id   = extractor.extract_dataset(ID_test, encode_vae_mean=vae_encode, batch_size=args.batch_size)
    
    print(f"[INFO] OOD 테스트 데이터 피처 추출 중...")
    F_ood  = extractor.extract_dataset(OOD,     encode_vae_mean=vae_encode, batch_size=args.batch_size)
    
    print(f"[INFO] 모든 특징 추출 완료:")
    print(f"[INFO] - F_val: {F_val.shape}")
    print(f"[INFO] - F_id: {F_id.shape}")
    print(f"[INFO] - F_ood: {F_ood.shape}")

    print(f"[INFO] ===== 마할라노비스 점수 계산 =====")
    print(f"[INFO] ID 검증 데이터 점수 계산 중...")
    S_val  = maha.score(F_val)     # ↑ OOD
    print(f"[INFO] ID 테스트 데이터 점수 계산 중...")
    S_id   = maha.score(F_id)
    print(f"[INFO] OOD 테스트 데이터 점수 계산 중...")
    S_ood  = maha.score(F_ood)
    
    print(f"[INFO] 점수 계산 완료:")
    print(f"[INFO] - ID 검증 점수 범위: {S_val.min():.3f} ~ {S_val.max():.3f}")
    print(f"[INFO] - ID 테스트 점수 범위: {S_id.min():.3f} ~ {S_id.max():.3f}")
    print(f"[INFO] - OOD 테스트 점수 범위: {S_ood.min():.3f} ~ {S_ood.max():.3f}")

    # 5) 임계 (ID-val만)
    print(f"[INFO] ===== 임계값 캘리브레이션 =====")
    print(f"[INFO] 목표 FPR: {args.target_fpr}")
    tau = calibrate_threshold_quantile(S_val, target_fpr=args.target_fpr)

    # 6) 지표
    print(f"[INFO] ===== 성능 평가 =====")
    metrics = compute_ood_metrics(S_id, S_ood)
    
    print(f"[SUCCESS] ===== OOD 탐지 평가 완료! =====")
    print(f"[RESULTS] 성능 지표:")
    print(f"[RESULTS] - AUROC: {metrics['auroc']:.4f}")
    print(f"[RESULTS] - AUPR-Out: {metrics['aupr_out']:.4f}")
    print(f"[RESULTS] - FPR95: {metrics['fpr95']:.4f}")
    print(f"[RESULTS] 임계값: {tau:.4f}")
    print(f"[RESULTS] ID 통과율: {float((S_id < tau).mean()):.4f} (목표: {1-args.target_fpr:.2f})")
    print(f"[RESULTS] OOD 탐지율: {float((S_ood >= tau).mean()):.4f}")

if __name__ == "__main__":
    main()
