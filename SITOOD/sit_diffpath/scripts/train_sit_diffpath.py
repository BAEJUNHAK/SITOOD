#!/usr/bin/env python3
"""
SiT-DiffPath 모델 학습 스크립트

사용법:
  python train_sit_diffpath.py --id_data_dir /path/to/id/data --config configs/default.yaml
"""

import argparse
import os
import sys
import yaml
import torch
from datetime import datetime

# 패키지 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from diffusers import AutoencoderKL
from sit_diffpath import SiTDiffPathOOD
from sit_diffpath.utils import DatasetLoader
from sit_diffpath.utils.sit_adapter_wrapper import get_sit_adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Train SiT-DiffPath OOD detection model")

    # 데이터 관련
    parser.add_argument("--id_data_dir", type=str, required=True,
                       help="ID 데이터셋 디렉토리 경로")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="최대 샘플 수 (None이면 전체 사용)")
    parser.add_argument("--sampling_strategy", choices=["auto", "equal", "proportional", "weighted", "random"],
                       default="auto", help="샘플링 전략 (클래스별 균등 샘플링)")

    # 모델 관련
    parser.add_argument("--n_steps", type=int, default=50,
                       help="샘플링 스텝 수")
    parser.add_argument("--use_enhanced", action="store_true", default=True,
                       help="확장 통계량 사용")
    parser.add_argument("--integration_method", choices=["euler", "heun"], default="euler",
                       help="적분 방법")

    # 학습 관련
    parser.add_argument("--batch_size", type=int, default=8,
                       help="배치 크기")
    parser.add_argument("--space", choices=["pixel", "latent"], default="latent",
                       help="입력 공간")
    parser.add_argument("--vae_model", type=str, default="stabilityai/sd-vae-ft-ema",
                       help="VAE 모델 이름")

    # GMM 관련
    parser.add_argument("--kde_bandwidth", type=float, default=5.0,
                       help="KDE 대역폭")
    parser.add_argument("--cv_folds", type=int, default=5,
                       help="Cross-validation fold 수")

    # 출력 관련
    parser.add_argument("--output_dir", type=str, default="./sit_diffpath_results",
                       help="결과 저장 디렉토리")
    parser.add_argument("--config", type=str, default=None,
                       help="설정 파일 경로")
    parser.add_argument("--device", type=str, default="auto",
                       help="디바이스 (auto, cuda, cpu)")

    # 기타
    parser.add_argument("--seed", type=int, default=42,
                       help="랜덤 시드")
    parser.add_argument("--quiet", action="store_true",
                       help="진행률 표시 끄기")

    return parser.parse_args()


def load_config(config_path: str):
    """설정 파일 로딩"""
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def setup_environment(args):
    """환경 설정"""
    # 랜덤 시드 설정
    torch.manual_seed(args.seed)

    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)

    # 디바이스 설정
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Random seed: {args.seed}")
    print(f"[INFO] Output directory: {args.output_dir}")

    return device


def load_models(args, device):
    """모델들 로딩"""
    print("\n[INFO] Loading models...")

    # SiT 어댑터 (자동 폴백 포함)
    sit_adapter = get_sit_adapter(
        cfg_scale=0.0,
        device=device,
        fallback_on_error=False  # 학습에서는 실제 모델 필요
    )
    print("[INFO] SiT adapter loaded")

    # VAE (latent space 사용시)
    vae = None
    if args.space == "latent":
        vae = AutoencoderKL.from_pretrained(args.vae_model).to(device).eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        print(f"[INFO] VAE loaded: {args.vae_model}")

    return sit_adapter, vae


def load_data(args):
    """데이터 로딩"""
    print(f"\n[INFO] Loading data from: {args.id_data_dir}")

    if not os.path.exists(args.id_data_dir):
        raise FileNotFoundError(f"데이터 디렉토리가 존재하지 않습니다: {args.id_data_dir}")

    # 데이터 로더 생성 (균등 샘플링 포함)
    loader = DatasetLoader(
        root_dirs=[args.id_data_dir],
        size=256,
        normalize=True,
        max_samples_per_dir=args.max_samples,
        sampling_strategy=args.sampling_strategy
    )

    # 데이터 로딩
    id_data = loader.load_single_dataset(args.id_data_dir, show_progress=not args.quiet)

    print(f"[INFO] Loaded {len(id_data)} ID samples")
    return id_data


def create_sit_diffpath_system(args, sit_adapter, device):
    """SiT-DiffPath 시스템 생성"""
    print("\n[INFO] Creating SiT-DiffPath system...")

    system = SiTDiffPathOOD(
        sit_adapter=sit_adapter,
        n_steps=args.n_steps,
        use_enhanced=args.use_enhanced,
        integration_method=args.integration_method,
        device=device
    )

    print(f"[INFO] System configuration:")
    print(f"  - Sampling steps: {args.n_steps}")
    print(f"  - Enhanced statistics: {args.use_enhanced}")
    print(f"  - Integration method: {args.integration_method}")

    return system


def train_model(args, sit_diffpath, id_data, vae):
    """모델 학습"""
    print("\n[INFO] Training SiT-DiffPath model...")

    # GMM 하이퍼파라미터 그리드
    gmm_param_grid = {
        'gmm__n_components': [20, 50, 100],
        'gmm__covariance_type': ['diag', 'full'],
        'gmm__max_iter': [200]
    }

    # 학습 실행
    sit_diffpath.fit(
        id_train_images=id_data,
        space=args.space,
        vae=vae,
        batch_size=args.batch_size,
        kde_bandwidth=args.kde_bandwidth,
        gmm_param_grid=gmm_param_grid,
        cv_folds=args.cv_folds,
        n_jobs=-1,
        show_progress=not args.quiet
    )

    print("[INFO] Training completed successfully!")
    return sit_diffpath


def save_results(args, sit_diffpath):
    """결과 저장"""
    print("\n[INFO] Saving results...")

    # 모델 저장
    model_path = os.path.join(args.output_dir, "sit_diffpath_model.pkl")
    sit_diffpath.save_model(model_path)

    # 설정 저장
    config_path = os.path.join(args.output_dir, "training_config.yaml")
    config = vars(args)
    config['timestamp'] = datetime.now().isoformat()
    config['model_info'] = sit_diffpath.get_model_info()

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"[INFO] Model saved: {model_path}")
    print(f"[INFO] Config saved: {config_path}")

    return model_path, config_path


def main():
    args = parse_args()

    # 설정 파일 로딩 (우선순위: CLI args > config file)
    if args.config:
        config = load_config(args.config)
        for key, value in config.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)

    print("=" * 60)
    print("SiT-DiffPath Model Training")
    print("=" * 60)

    try:
        # 1. 환경 설정
        device = setup_environment(args)

        # 2. 모델 로딩
        sit_adapter, vae = load_models(args, device)

        # 3. 데이터 로딩
        id_data = load_data(args)

        # 4. SiT-DiffPath 시스템 생성
        sit_diffpath = create_sit_diffpath_system(args, sit_adapter, device)

        # 5. 모델 학습
        sit_diffpath = train_model(args, sit_diffpath, id_data, vae)

        # 6. 결과 저장
        model_path, config_path = save_results(args, sit_diffpath)

        # 7. 완료 메시지
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Model: {model_path}")
        print(f"Config: {config_path}")
        print(f"Model info: {sit_diffpath.get_model_info()}")

    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()