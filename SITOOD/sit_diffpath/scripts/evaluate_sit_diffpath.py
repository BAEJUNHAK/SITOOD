#!/usr/bin/env python3
"""
SiT-DiffPath 모델 평가 스크립트

사용법:
  python evaluate_sit_diffpath.py --model_path model.pkl --id_data_dir /path/to/id --ood_data_dir /path/to/ood
"""

import argparse
import os
import sys
import json
import torch
from datetime import datetime

# 패키지 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from diffusers import AutoencoderKL
from sit_diffpath import SiTDiffPathOOD
from sit_diffpath.utils import DatasetLoader, evaluate_multiple_methods
from sit_diffpath.utils.sit_adapter_wrapper import get_sit_adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SiT-DiffPath OOD detection model")

    # 모델 관련
    parser.add_argument("--model_path", type=str, required=True,
                       help="학습된 모델 경로 (.pkl)")

    # 데이터 관련
    parser.add_argument("--id_data_dir", type=str, required=True,
                       help="ID 테스트 데이터 디렉토리")
    parser.add_argument("--ood_data_dirs", type=str, nargs="+", required=True,
                       help="OOD 데이터 디렉토리들")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="최대 샘플 수")
    parser.add_argument("--sampling_strategy", choices=["auto", "equal", "proportional", "weighted", "random"],
                       default="auto", help="샘플링 전략 (클래스별 균등 샘플링)")

    # 평가 관련
    parser.add_argument("--methods", type=str, nargs="+",
                       choices=["1d", "6d", "enhanced"], default=["1d", "6d", "enhanced"],
                       help="평가할 방법들")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="배치 크기")
    parser.add_argument("--space", choices=["pixel", "latent"], default="latent",
                       help="입력 공간")
    parser.add_argument("--vae_model", type=str, default="stabilityai/sd-vae-ft-ema",
                       help="VAE 모델")

    # 출력 관련
    parser.add_argument("--output_dir", type=str, default="./evaluation_results",
                       help="결과 저장 디렉토리")
    parser.add_argument("--device", type=str, default="auto",
                       help="디바이스")

    # 기타
    parser.add_argument("--quiet", action="store_true",
                       help="진행률 표시 끄기")

    return parser.parse_args()


def setup_environment(args):
    """환경 설정"""
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Output directory: {args.output_dir}")

    return device


def load_model_and_adapters(args, device):
    """모델 및 어댑터 로딩"""
    print("\n[INFO] Loading models...")

    # SiT 어댑터 (자동 폴백 포함)
    sit_adapter = get_sit_adapter(
        cfg_scale=0.0,
        device=device,
        fallback_on_error=False  # 평가에서는 실제 모델 필요
    )
    print("[INFO] SiT adapter loaded")

    # VAE
    vae = None
    if args.space == "latent":
        vae = AutoencoderKL.from_pretrained(args.vae_model).to(device).eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        print(f"[INFO] VAE loaded: {args.vae_model}")

    # SiT-DiffPath 시스템 생성 및 모델 로딩
    sit_diffpath = SiTDiffPathOOD(sit_adapter, device=device)
    sit_diffpath.load_model(args.model_path)
    print(f"[INFO] SiT-DiffPath model loaded: {args.model_path}")

    return sit_diffpath, vae


def load_datasets(args):
    """데이터셋들 로딩"""
    print(f"\n[INFO] Loading datasets...")

    # 모든 디렉토리 리스트
    all_dirs = [args.id_data_dir] + args.ood_data_dirs

    # 존재하지 않는 디렉토리 확인
    for data_dir in all_dirs:
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"데이터 디렉토리가 존재하지 않습니다: {data_dir}")

    # 데이터 로더 생성 (균등 샘플링 포함)
    loader = DatasetLoader(
        root_dirs=all_dirs,
        size=256,
        normalize=True,
        max_samples_per_dir=args.max_samples,
        sampling_strategy=args.sampling_strategy
    )

    # 데이터 로딩
    datasets = {}

    # ID 데이터
    id_data = loader.load_single_dataset(args.id_data_dir, show_progress=not args.quiet)
    datasets['ID'] = id_data
    print(f"[INFO] ID: {len(id_data)} samples")

    # OOD 데이터들
    for i, ood_dir in enumerate(args.ood_data_dirs):
        ood_data = loader.load_single_dataset(ood_dir, show_progress=not args.quiet)
        ood_name = f"OOD_{i+1}_{os.path.basename(ood_dir)}"
        datasets[ood_name] = ood_data
        print(f"[INFO] {ood_name}: {len(ood_data)} samples")

    return datasets


def compute_scores(args, sit_diffpath, datasets, vae):
    """모든 데이터셋에 대해 점수 계산"""
    print(f"\n[INFO] Computing OOD scores...")

    all_scores = {}

    for dataset_name, data in datasets.items():
        print(f"\n[INFO] Processing {dataset_name}...")

        scores_dict = {}
        for method in args.methods:
            if method not in sit_diffpath._get_available_methods():
                print(f"[WARNING] Method {method} not available, skipping")
                continue

            print(f"  Computing {method} scores...")
            scores = sit_diffpath.score(
                data,
                space=args.space,
                vae=vae,
                method=method,
                batch_size=args.batch_size,
                show_progress=not args.quiet
            )
            scores_dict[method] = scores

        all_scores[dataset_name] = scores_dict

    return all_scores


def evaluate_performance(args, all_scores):
    """성능 평가 및 결과 저장"""
    print(f"\n[INFO] Evaluating performance...")

    # ID 데이터 점수
    id_scores_dict = all_scores['ID']

    # 각 OOD 데이터셋에 대해 평가
    all_results = {}

    for dataset_name, ood_scores_dict in all_scores.items():
        if dataset_name == 'ID':
            continue

        print(f"\n[INFO] Evaluating against {dataset_name}...")

        # 결과 저장 디렉토리
        result_dir = os.path.join(args.output_dir, dataset_name)

        # 평가 실행
        results = evaluate_multiple_methods(
            id_scores_dict=id_scores_dict,
            ood_scores_dict=ood_scores_dict,
            save_dir=result_dir,
            dataset_name=dataset_name
        )

        all_results[dataset_name] = results

    return all_results


def save_summary(args, all_results, all_scores):
    """종합 결과 저장"""
    print(f"\n[INFO] Saving summary...")

    # 종합 결과 JSON
    summary = {
        'timestamp': datetime.now().isoformat(),
        'model_path': args.model_path,
        'evaluation_config': vars(args),
        'results': all_results
    }

    summary_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # 텍스트 요약
    summary_text_path = os.path.join(args.output_dir, "evaluation_summary.txt")
    with open(summary_text_path, 'w') as f:
        f.write("SiT-DiffPath Evaluation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Timestamp: {summary['timestamp']}\n\n")

        # 각 OOD 데이터셋별 결과
        for dataset_name, methods_results in all_results.items():
            f.write(f"{dataset_name}:\n")
            f.write("-" * 30 + "\n")

            for method, metrics in methods_results.items():
                f.write(f"  {method:>10}: ")
                f.write(f"AUROC={metrics['auroc']:.3f}, ")
                f.write(f"FPR95={metrics['fpr95']:.3f}, ")
                f.write(f"AUPR={metrics['aupr_out']:.3f}\n")

            # 최고 성능 방법
            best_method = max(methods_results.keys(), key=lambda x: methods_results[x]['auroc'])
            f.write(f"  Best: {best_method} (AUROC={methods_results[best_method]['auroc']:.3f})\n\n")

    print(f"[INFO] Summary saved:")
    print(f"  - {summary_path}")
    print(f"  - {summary_text_path}")

    return summary_path


def print_results_summary(all_results):
    """결과 요약 출력"""
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)

    for dataset_name, methods_results in all_results.items():
        print(f"\n{dataset_name}:")
        print("-" * 50)

        for method, metrics in methods_results.items():
            auroc = metrics['auroc']
            fpr95 = metrics['fpr95']
            aupr = metrics['aupr_out']

            print(f"  {method:>10}: AUROC={auroc:.3f}, FPR95={fpr95:.3f}, AUPR={aupr:.3f}")

        # 최고 성능
        best_method = max(methods_results.keys(), key=lambda x: methods_results[x]['auroc'])
        best_auroc = methods_results[best_method]['auroc']
        print(f"  {'Best':>10}: {best_method} (AUROC={best_auroc:.3f})")


def main():
    args = parse_args()

    print("=" * 70)
    print("SiT-DiffPath Model Evaluation")
    print("=" * 70)

    try:
        # 1. 환경 설정
        device = setup_environment(args)

        # 2. 모델 및 어댑터 로딩
        sit_diffpath, vae = load_model_and_adapters(args, device)

        # 3. 데이터셋 로딩
        datasets = load_datasets(args)

        # 4. 점수 계산
        all_scores = compute_scores(args, sit_diffpath, datasets, vae)

        # 5. 성능 평가
        all_results = evaluate_performance(args, all_scores)

        # 6. 결과 저장
        summary_path = save_summary(args, all_results, all_scores)

        # 7. 결과 요약 출력
        print_results_summary(all_results)

        print(f"\n[INFO] Evaluation completed successfully!")
        print(f"[INFO] Results saved in: {args.output_dir}")

    except Exception as e:
        print(f"\n[ERROR] Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()