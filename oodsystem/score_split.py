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

def load_tensor_dataset(root_path, max_samples=None):
    """일반적인 텐서 데이터셋 로드 함수"""
    # 프로젝트 루트 기준으로 경로 설정
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(project_root, root_path)
    
    paths = scan(full_path)
    if max_samples is not None:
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

def load_ood_test_tensors(root_path="ninco_data/NINCO/NINCO_OOD_classes", max_samples=None):
    """OOD 테스트 데이터 로드"""
    return load_tensor_dataset(root_path, max_samples)

def load_artifacts(load_dir: str):
    with open(os.path.join(load_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    pca_maha = np.load(os.path.join(load_dir, "pca_maha.npz"))
    maha = PCAMahalanobis(pca_dim=int(pca_maha["pca_dim"]), lambda_reg=float(cfg["lambda_reg"]))
    # rebuild PCA
    maha.pca = type(maha.pca)(n_components=int(pca_maha["pca_dim"]))  # dummy PCA instance
    maha.pca.components_ = pca_maha["pca_components"]
    maha.pca.mean_ = pca_maha["pca_mean"]
    maha.pca.n_features_in_ = maha.pca.components_.shape[1]
    maha.mu = pca_maha["mu"]
    maha.cov_inv = pca_maha["cov_inv"]
    # GMM (optional)
    gmm = None
    gmm_path = os.path.join(load_dir, "gmm.npz")
    if os.path.exists(gmm_path):
        g = np.load(gmm_path)
        pca = maha.pca
        gmm = GMMDensity(pca, n_components=int(g["n_components"]), covariance_type=str(g["covariances"].dtype))
        # scikit의 내부 속성 복원은 간단치 않으므로, 여기서는 평가에 GMM를 다시 fit하거나
        # 또는 저장 시 torch.save(pickle) 방식을 사용하세요. 이번 버전은 마할라 중심으로 진행합니다.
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
    ID_val  = load_id_val_tensors(root_path=args.id_val_root, max_samples=args.max_samples)
    ID_test = load_id_test_tensors(root_path=args.id_test_root, max_samples=args.max_samples)
    OOD     = load_ood_test_tensors(root_path=args.ood_test_root, max_samples=args.max_samples)
    
    print(f"[INFO] 데이터 로드 완료 - ID_val: {ID_val.shape}, ID_test: {ID_test.shape}, OOD: {OOD.shape}")

    if ID_val.shape[0] == 0 or ID_test.shape[0] == 0 or OOD.shape[0] == 0:
        print("[ERROR] 일부 데이터셋이 비어있습니다. 경로를 확인해주세요.")
        return

    F_val  = extractor.extract_dataset(ID_val,  encode_vae_mean=vae_encode, batch_size=args.batch_size)
    F_id   = extractor.extract_dataset(ID_test, encode_vae_mean=vae_encode, batch_size=args.batch_size)
    F_ood  = extractor.extract_dataset(OOD,     encode_vae_mean=vae_encode, batch_size=args.batch_size)
    
    print(f"[INFO] 특징 추출 완료 - F_val: {F_val.shape}, F_id: {F_id.shape}, F_ood: {F_ood.shape}")

    S_val  = maha.score(F_val)     # ↑ OOD
    S_id   = maha.score(F_id)
    S_ood  = maha.score(F_ood)

    # 5) 임계 (ID-val만)
    tau = calibrate_threshold_quantile(S_val, target_fpr=args.target_fpr)

    # 6) 지표
    metrics = compute_ood_metrics(S_id, S_ood)
    print("[METRICS]", metrics)
    print("[THRESHOLD]", tau)
    print("[ID pass rate]", float((S_id <  tau).mean()))
    print("[OOD flag rate]", float((S_ood >= tau).mean()))

if __name__ == "__main__":
    main()
