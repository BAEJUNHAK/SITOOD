# Enhanced OOD 탐지 평가 (GMM + 앙상블 지원)
# score_split_enhanced.py
import os, json, argparse
import numpy as np
import torch

from midfeat_ood_core import MidFeatureExtractor, PCAMahalanobis, GMMDensity, KNNScorer, \
                              calibrate_threshold_quantile, calibrate_threshold_evt_gpd, \
                              compute_ood_metrics, ensemble_scores_enhanced
from sit_binding import bind_adapter

# 기존 데이터 로더 함수들 (score_split.py와 동일)
import os
from PIL import Image
from torchvision import transforms

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG", ".JPG", ".PNG"}

def scan(root):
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
    img = Image.open(path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    x = tf(img) * 2 - 1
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
    return load_tensor_dataset(root_path, max_samples)

def load_id_test_tensors(root_path="splits/imagenet_in_k3", max_samples=None):
    return load_tensor_dataset(root_path, max_samples)

def load_ood_test_tensors(root_path="ninco_data/NINCO/NINCO_OOD_classes", max_samples=None, balanced=False, samples_per_class=20):
    return load_tensor_dataset(root_path, max_samples, balanced, samples_per_class)

def load_artifacts_enhanced(load_dir: str):
    """GMM + KNN 지원 포함한 아티팩트 로더"""
    print(f"[INFO] 아티팩트 로드 중: {load_dir}")
    
    with open(os.path.join(load_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    print(f"[INFO] 설정 로드 완료: {cfg}")
    
    # Mahalanobis 로드
    pca_maha = np.load(os.path.join(load_dir, "pca_maha.npz"))
    use_ledoit_wolf = bool(pca_maha.get("use_ledoit_wolf", False))
    maha = PCAMahalanobis(pca_dim=int(pca_maha["pca_dim"]), 
                         lambda_reg=float(cfg["lambda_reg"]),
                         use_ledoit_wolf=use_ledoit_wolf)
    
    # PCA 복원
    from sklearn.decomposition import PCA
    maha.pca = PCA(n_components=int(pca_maha["pca_dim"]))
    maha.pca.components_ = pca_maha["pca_components"]
    maha.pca.mean_ = pca_maha["pca_mean"]
    maha.pca.n_features_in_ = int(pca_maha.get("pca_n_features_in", maha.pca.components_.shape[1]))
    maha.pca.n_components_ = int(pca_maha["pca_dim"])
    
    if "pca_explained_variance" in pca_maha:
        maha.pca.explained_variance_ = pca_maha["pca_explained_variance"]
    else:
        maha.pca.explained_variance_ = np.ones(maha.pca.n_components_)
    
    if "pca_explained_variance_ratio" in pca_maha:
        maha.pca.explained_variance_ratio_ = pca_maha["pca_explained_variance_ratio"]
    else:
        maha.pca.explained_variance_ratio_ = np.ones(maha.pca.n_components_) / maha.pca.n_components_
    
    if "pca_singular_values" in pca_maha:
        maha.pca.singular_values_ = pca_maha["pca_singular_values"]
    else:
        maha.pca.singular_values_ = np.sqrt(maha.pca.explained_variance_)
    
    maha.mu = pca_maha["mu"]
    maha.cov_inv = pca_maha["cov_inv"]
    
    print(f"[INFO] Mahalanobis 복원 완료")
    
    # GMM 로드 (있다면)
    gmm = None
    gmm_path = os.path.join(load_dir, "gmm.npz")
    if os.path.exists(gmm_path):
        print(f"[INFO] GMM 파일 발견, 로드 중...")
        gmm_data = np.load(gmm_path)
        
        from sklearn.mixture import GaussianMixture
        
        # GMM sklearn 객체 복원
        gmm_sklearn = GaussianMixture(
            n_components=int(gmm_data["n_components"]),
            covariance_type=str(gmm_data["covariance_type"]),
            reg_covar=float(gmm_data.get("reg_covar", 1e-4))
        )
        
        # GMM 파라미터 복원
        gmm_sklearn.weights_ = gmm_data["weights"]
        gmm_sklearn.means_ = gmm_data["means"]
        gmm_sklearn.covariances_ = gmm_data["covariances"]
        gmm_sklearn.n_components = int(gmm_data["n_components"])
        gmm_sklearn.covariance_type = str(gmm_data["covariance_type"])
        
        # precisions_cholesky_ 계산
        try:
            from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
            gmm_sklearn.precisions_cholesky_ = _compute_precision_cholesky(
                gmm_sklearn.covariances_, gmm_sklearn.covariance_type
            )
        except ImportError:
            print(f"[WARNING] precisions_cholesky_ 계산을 건너뜁니다. 수동 계산합니다.")
            if gmm_sklearn.covariance_type == 'diag':
                gmm_sklearn.precisions_cholesky_ = 1.0 / np.sqrt(gmm_sklearn.covariances_)
            elif gmm_sklearn.covariance_type == 'full':
                gmm_sklearn.precisions_cholesky_ = np.array([
                    np.linalg.cholesky(np.linalg.inv(cov)) 
                    for cov in gmm_sklearn.covariances_
                ])
            else:
                gmm_sklearn.precisions_cholesky_ = gmm_sklearn.covariances_
        
        # GMMDensity 객체 생성 (공통 PCA 사용)
        gmm = GMMDensity(n_components=gmm_sklearn.n_components, 
                        covariance_type=gmm_sklearn.covariance_type,
                        reg_covar=float(gmm_data.get("reg_covar", 1e-4)))
        gmm.gmm = gmm_sklearn
        print(f"[INFO] GMM 복원 완료 - 컴포넌트: {gmm_sklearn.n_components}")
    
    # KNN 로드 (있다면)
    knn = None
    knn_path = os.path.join(load_dir, "knn.npz")
    if os.path.exists(knn_path):
        print(f"[INFO] KNN 파일 발견, 로드 중...")
        knn_data = np.load(knn_path)
        
        from sklearn.neighbors import NearestNeighbors
        
        # KNN 객체 생성 (공통 PCA 사용)
        knn = KNNScorer(
            k=int(knn_data["k"]),
            metric=str(knn_data["metric"]),
            use_kth_distance=bool(knn_data["use_kth_distance"])
        )
        
        # KNN 모델 복원
        if "fit_X" in knn_data:
            knn.knn = NearestNeighbors(n_neighbors=knn.k, metric=knn.metric, n_jobs=-1)
            knn.knn.fit(knn_data["fit_X"])
            print(f"[INFO] KNN 복원 완료 - k={knn.k}, metric={knn.metric}")
        else:
            print(f"[WARNING] KNN fit 데이터가 없어 런타임에 재학습이 필요합니다.")
    
    return maha, gmm, knn, cfg

def ensemble_scores(maha_scores, gmm_scores=None, weights=None, method="rank"):
    """앙상블 점수 계산"""
    if gmm_scores is None:
        return maha_scores
    
    if weights is None:
        weights = [0.6, 0.4]  # Mahalanobis: 60%, GMM: 40%
    
    if method == "rank":
        # 방법 1: 랭크 기반 앙상블 (가장 robust)
        from scipy.stats import rankdata
        maha_rank = rankdata(maha_scores)
        gmm_rank = rankdata(gmm_scores)
        ensemble = weights[0] * maha_rank + weights[1] * gmm_rank
        
    elif method == "zscore":
        # 방법 2: Z-score 정규화
        maha_norm = (maha_scores - np.mean(maha_scores)) / (np.std(maha_scores) + 1e-12)
        gmm_norm = (gmm_scores - np.mean(gmm_scores)) / (np.std(gmm_scores) + 1e-12)
        ensemble = weights[0] * maha_norm + weights[1] * gmm_norm
        
    elif method == "simple":
        # 방법 3: 단순 가중 평균 (스케일 무시)
        ensemble = weights[0] * maha_scores + weights[1] * gmm_scores
        
    else:
        raise ValueError(f"Unknown ensemble method: {method}")
    
    return ensemble

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default="./artifacts")
    ap.add_argument("--id-val-root", type=str, default="splits/imagenet_val_k2")
    ap.add_argument("--id-test-root", type=str, default="splits/imagenet_in_k3")
    ap.add_argument("--ood-test-root", type=str, default="ninco_data/NINCO/NINCO_OOD_classes")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--target-fpr", type=float, default=0.05)
    ap.add_argument("--use-evt", action="store_true", help="Use EVT/GPD threshold instead of quantile")
    ap.add_argument("--evt-tail-fraction", type=float, default=0.1, help="EVT tail fraction (default 0.1)")
    ap.add_argument("--ensemble", action="store_true", help="Use ensemble if multiple models available")
    ap.add_argument("--ensemble-method", type=str, default="rank", choices=["rank", "zscore", "simple"])
    ap.add_argument("--weights", type=str, default="", help="Ensemble weights like 'maha:0.4,gmm:0.3,knn:0.3'")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 아티팩트 로드 (GMM + KNN 포함)
    maha, gmm, knn, cfg = load_artifacts_enhanced(args.artifacts)
    
    # 2) SiT/vae 바인딩
    sit_adapter, vae_encode, expect_latent = bind_adapter(device=device)

    # 3) 추출기 (새로운 옵션들 적용)
    extractor = MidFeatureExtractor(
        sit_adapter=sit_adapter,
        block_ids=tuple(cfg["blocks"]),
        t_list=tuple(cfg["t_list"]),
        expect_latent=bool(cfg["expect_latent"]),
        device=device,
        use_amp=True,
        agg=cfg.get("agg", "mean"),
        per_sample_noise=cfg.get("per_sample_noise", False)
    )

    # 4) 데이터 로드 → 피처 추출
    print(f"[INFO] ===== Enhanced OOD 탐지 평가 시작 =====")
    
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

    print(f"[INFO] ===== 중간 피처 추출 =====")
    F_val  = extractor.extract_dataset(ID_val,  encode_vae_mean=vae_encode, batch_size=args.batch_size)
    F_id   = extractor.extract_dataset(ID_test, encode_vae_mean=vae_encode, batch_size=args.batch_size)
    F_ood  = extractor.extract_dataset(OOD,     encode_vae_mean=vae_encode, batch_size=args.batch_size)

    # 5) 점수 계산 (공통 PCA 공간에서)
    print(f"[INFO] ===== 점수 계산 =====")
    
    # 모든 데이터를 공통 PCA 공간으로 변환
    print(f"[INFO] 공통 PCA 공간으로 변환 중...")
    F_val_norm = maha.transform(F_val)   # (N_val, pca_dim), L2 정규화됨
    F_id_norm = maha.transform(F_id)     # (N_id, pca_dim), L2 정규화됨  
    F_ood_norm = maha.transform(F_ood)   # (N_ood, pca_dim), L2 정규화됨
    
    score_dict_val = {}
    score_dict_id = {}
    score_dict_ood = {}
    
    # Mahalanobis 점수 (이미 transform에서 계산된 공간에서)
    S_val_maha  = maha.score(F_val)
    S_id_maha   = maha.score(F_id)
    S_ood_maha  = maha.score(F_ood)
    score_dict_val["maha"] = S_val_maha
    score_dict_id["maha"] = S_id_maha
    score_dict_ood["maha"] = S_ood_maha
    print(f"[INFO] Mahalanobis 점수 완료")
    
    # GMM 점수 (동일한 PCA 공간에서)
    if gmm is not None:
        print(f"[INFO] GMM 점수 계산 중...")
        S_val_gmm  = gmm.score(F_val_norm)
        S_id_gmm   = gmm.score(F_id_norm)
        S_ood_gmm  = gmm.score(F_ood_norm)
        score_dict_val["gmm"] = S_val_gmm
        score_dict_id["gmm"] = S_id_gmm
        score_dict_ood["gmm"] = S_ood_gmm
        print(f"[INFO] GMM 점수 완료")
    
    # KNN 점수 (동일한 PCA 공간에서)
    if knn is not None:
        print(f"[INFO] KNN 점수 계산 중...")
        S_val_knn  = knn.score(F_val_norm)
        S_id_knn   = knn.score(F_id_norm)
        S_ood_knn  = knn.score(F_ood_norm)
        score_dict_val["knn"] = S_val_knn
        score_dict_id["knn"] = S_id_knn
        score_dict_ood["knn"] = S_ood_knn
        print(f"[INFO] KNN 점수 완료")
    
    # 앙상블 또는 최고 성능 모델 선택
    if args.ensemble and len(score_dict_val) > 1:
        # 가중치 파싱
        weights = {}
        if args.weights:
            for item in args.weights.split(","):
                if ":" in item:
                    name, weight = item.split(":")
                    weights[name.strip()] = float(weight)
        
        print(f"[INFO] 앙상블 점수 계산 중... 방법: {args.ensemble_method}, 가중치: {weights}")
        S_val_final  = ensemble_scores_enhanced(score_dict_val, weights, method=args.ensemble_method)
        S_id_final   = ensemble_scores_enhanced(score_dict_id, weights, method=args.ensemble_method)
        S_ood_final  = ensemble_scores_enhanced(score_dict_ood, weights, method=args.ensemble_method)
    elif len(score_dict_val) == 1:
        # 단일 모델만 있는 경우
        model_name = list(score_dict_val.keys())[0]
        print(f"[INFO] 단일 모델 사용: {model_name}")
        S_val_final = score_dict_val[model_name]
        S_id_final = score_dict_id[model_name]
        S_ood_final = score_dict_ood[model_name]
    else:
        # 앙상블 안 쓰고 여러 모델 있는 경우 - Mahalanobis 기본 선택
        print(f"[INFO] 앙상블 비활성화, Mahalanobis 사용")
        S_val_final, S_id_final, S_ood_final = S_val_maha, S_id_maha, S_ood_maha

    # 6) 임계값 & 평가
    print(f"[INFO] ===== 성능 평가 =====")
    
    if args.use_evt:
        print(f"[INFO] EVT/GPD 임계값 계산 중... (tail fraction: {args.evt_tail_fraction})")
        tau = calibrate_threshold_evt_gpd(S_val_final, target_fpr=args.target_fpr, 
                                         tail_fraction=args.evt_tail_fraction)
    else:
        print(f"[INFO] Quantile 임계값 계산 중...")
        tau = calibrate_threshold_quantile(S_val_final, target_fpr=args.target_fpr)
    
    metrics = compute_ood_metrics(S_id_final, S_ood_final)
    
    print(f"[SUCCESS] ===== Enhanced OOD 탐지 완료! =====")
    print(f"[RESULTS] 성능 지표:")
    print(f"[RESULTS] - AUROC: {metrics['auroc']:.4f}")
    print(f"[RESULTS] - AUPR-Out: {metrics['aupr_out']:.4f}")
    print(f"[RESULTS] - FPR95: {metrics['fpr95']:.4f}")
    print(f"[RESULTS] 임계값: {tau:.4f}")
    print(f"[RESULTS] ID 통과율: {float((S_id_final < tau).mean()):.4f} (목표: {1-args.target_fpr:.2f})")
    print(f"[RESULTS] OOD 탐지율: {float((S_ood_final >= tau).mean()):.4f}")
    
    # 개별 모델 성능도 출력
    if len(score_dict_val) > 1:
        print(f"\n[DETAILS] 개별 모델 성능:")
        
        for model_name in score_dict_val.keys():
            model_metrics = compute_ood_metrics(score_dict_id[model_name], score_dict_ood[model_name])
            print(f"[DETAILS] {model_name.upper()} - AUROC: {model_metrics['auroc']:.4f}, FPR95: {model_metrics['fpr95']:.4f}")
        
        if args.ensemble:
            print(f"[DETAILS] Ensemble ({args.ensemble_method}) - AUROC: {metrics['auroc']:.4f}, FPR95: {metrics['fpr95']:.4f}")
    
    print(f"\n[CONFIG] 실험 설정:")
    print(f"[CONFIG] - Aggregation: {cfg.get('agg', 'mean')}")
    print(f"[CONFIG] - 블록: {cfg['blocks']}")
    print(f"[CONFIG] - 시간 t: {cfg['t_list']}")
    print(f"[CONFIG] - Ledoit-Wolf: {cfg.get('use_ledoit_wolf', False)}")
    print(f"[CONFIG] - 샘플별 noise: {cfg.get('per_sample_noise', False)}")
    if args.use_evt:
        print(f"[CONFIG] - 임계값 방법: EVT/GPD (tail: {args.evt_tail_fraction})")
    else:
        print(f"[CONFIG] - 임계값 방법: Quantile")
    if args.ensemble:
        print(f"[CONFIG] - 앙상블: {args.ensemble_method} ({args.weights if args.weights else 'uniform'})")

if __name__ == "__main__":
    main()
