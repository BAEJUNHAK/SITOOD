#!/usr/bin/env python3
"""
SiT-DiffPath 기본 사용 예시

이 스크립트는 SiT-DiffPath 시스템의 기본적인 사용법을 보여줍니다.
"""

import sys
import os

# SiT-DiffPath 패키지 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
from diffusers import AutoencoderKL

# SiT-DiffPath 모듈들
from sit_diffpath import SiTDiffPathOOD
from sit_diffpath.utils import DatasetLoader, compute_ood_metrics, plot_score_distribution
from sit_diffpath.utils.sit_adapter_wrapper import get_sit_adapter


def main():
    print("=" * 60)
    print("SiT-DiffPath OOD Detection - Basic Usage Example")
    print("=" * 60)

    # === 1. 설정 ===
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    # === 2. 모델 로딩 ===
    print("\n[INFO] Loading models...")

    # SiT 어댑터 로딩 (자동 폴백 포함)
    sit_adapter = get_sit_adapter(
        cfg_scale=0.0,  # CFG=0 권장 (unconditional)
        device=device,
        fallback_on_error=True  # 실제 모델 없으면 데모용 폴백 사용
    )
    print("[INFO] SiT adapter loaded")

    # VAE 로딩 (latent space 사용을 위해)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    print("[INFO] VAE loaded")

    # === 3. SiT-DiffPath 시스템 초기화 ===
    print("\n[INFO] Initializing SiT-DiffPath system...")
    sit_diffpath = SiTDiffPathOOD(
        sit_adapter=sit_adapter,
        n_steps=20,           # 샘플링 스텝 수 (빠른 테스트용)
        use_enhanced=True,    # 확장 통계량 사용
        integration_method="euler",
        device=device
    )
    print("[INFO] SiT-DiffPath system initialized")

    # === 4. 데이터 로딩 ===
    print("\n[INFO] Loading datasets...")

    # 예시 데이터 경로들 (실제 경로로 수정 필요)
    data_dirs = [
        "/path/to/id_dataset",      # ID 데이터셋
        "/path/to/ood_dataset_1",   # OOD 데이터셋 1
        "/path/to/ood_dataset_2",   # OOD 데이터셋 2
    ]

    # 실제 사용 시에는 위 경로들을 실제 데이터 경로로 수정하고
    # 아래 더미 데이터 생성 부분을 제거하세요.
    print("[WARNING] Using dummy data for demonstration.")
    print("          Please modify data_dirs with actual dataset paths.")

    # === 더미 데이터 생성 (실제 사용 시 제거) ===
    print("\n[INFO] Generating dummy data...")
    batch_size = 8
    image_size = 256

    # 더미 ID 데이터 (약간의 구조를 가진 이미지들)
    id_data = torch.randn(batch_size, 3, image_size, image_size) * 0.5
    id_data[:, :, 64:192, 64:192] += 0.5  # 중앙에 밝은 패치

    # 더미 OOD 데이터 (완전한 노이즈)
    ood_data = torch.randn(batch_size, 3, image_size, image_size)

    print(f"[INFO] ID data shape: {id_data.shape}")
    print(f"[INFO] OOD data shape: {ood_data.shape}")

    # === 5. 모델 학습 ===
    print("\n[INFO] Training SiT-DiffPath on ID data...")
    sit_diffpath.fit(
        id_train_images=id_data,
        space="latent",
        vae=vae,
        batch_size=4,               # 더 작은 배치 (메모리 절약)
        show_progress=True
    )

    # === 6. OOD 점수 계산 ===
    print("\n[INFO] Computing OOD scores...")

    # ID 테스트 점수 (학습과 동일한 데이터 사용, 실제로는 별도 테스트 세트 사용)
    id_scores_1d = sit_diffpath.score(id_data, space="latent", vae=vae, method="1d", batch_size=4)
    id_scores_6d = sit_diffpath.score(id_data, space="latent", vae=vae, method="6d", batch_size=4)
    id_scores_enhanced = sit_diffpath.score(id_data, space="latent", vae=vae, method="enhanced", batch_size=4)

    # OOD 점수
    ood_scores_1d = sit_diffpath.score(ood_data, space="latent", vae=vae, method="1d", batch_size=4)
    ood_scores_6d = sit_diffpath.score(ood_data, space="latent", vae=vae, method="6d", batch_size=4)
    ood_scores_enhanced = sit_diffpath.score(ood_data, space="latent", vae=vae, method="enhanced", batch_size=4)

    # === 7. 성능 평가 ===
    print("\n[INFO] Evaluating performance...")

    methods = {
        "1D": (id_scores_1d, ood_scores_1d),
        "6D": (id_scores_6d, ood_scores_6d),
        "Enhanced": (id_scores_enhanced, ood_scores_enhanced)
    }

    results = {}
    for method_name, (id_scores, ood_scores) in methods.items():
        metrics = compute_ood_metrics(id_scores, ood_scores)
        results[method_name] = metrics

        print(f"\n{method_name} Method:")
        print(f"  AUROC: {metrics['auroc']:.3f}")
        print(f"  FPR95: {metrics['fpr95']:.3f}")
        print(f"  AUPR-Out: {metrics['aupr_out']:.3f}")

    # === 8. 결과 시각화 ===
    print("\n[INFO] Creating visualizations...")
    os.makedirs("./results", exist_ok=True)

    for method_name, (id_scores, ood_scores) in methods.items():
        plot_path = f"./results/{method_name.lower()}_distribution.png"
        plot_score_distribution(
            id_scores, ood_scores, plot_path,
            title=f"SiT-DiffPath {method_name} - Score Distribution"
        )
        print(f"[INFO] Saved plot: {plot_path}")

    # === 9. 모델 저장 ===
    model_save_path = "./results/sit_diffpath_model.pkl"
    sit_diffpath.save_model(model_save_path)
    print(f"[INFO] Model saved: {model_save_path}")

    # === 10. 요약 ===
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    best_method = max(results.keys(), key=lambda x: results[x]['auroc'])
    best_auroc = results[best_method]['auroc']

    print(f"Best performing method: {best_method}")
    print(f"Best AUROC: {best_auroc:.3f}")
    print(f"Model info: {sit_diffpath.get_model_info()}")

    print("\nFiles created:")
    print("  - ./results/*_distribution.png: Score distribution plots")
    print("  - ./results/sit_diffpath_model.pkl: Trained model")
    print("  - ./results/sit_diffpath_model_meta.json: Model metadata")

    print("\n[INFO] Example completed successfully!")


if __name__ == "__main__":
    main()