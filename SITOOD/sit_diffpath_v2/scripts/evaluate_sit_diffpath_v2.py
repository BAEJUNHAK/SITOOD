#!/usr/bin/env python3
"""
Evaluation script for SiT-DiffPath v2
=====================================

Usage:
!python sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
    --model_path "./runs/sit_diffpath_v2_balanced/sit_diffpath_v2_model.pkl" \
    --id_data_dir "/content/drive/MyDrive/PIL개인연구/SiT/splits/imagenet_val_k2" \
    --ood_data_dirs "/content/drive/MyDrive/PIL개인연구/SiT/ninco_data/NINCO/NINCO_OOD_classes" \
    --max_samples 500 \
    --sampling_strategy equal \
    --output_dir "./runs/evaluation_v2_balanced"
"""

import os
import sys
import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt

# Add parent directories to path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir.parent.parent))
sys.path.append(str(current_dir.parent.parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import json

# Import SiT-DiffPath v2
from sit_diffpath_v2.core.ood_system import SiTDiffPathV2

# Import utilities
try:
    from sit_adapter import SiTAdapter
    print("[INFO] SiTAdapter imported successfully")
except ImportError:
    print("[WARNING] SiTAdapter not found. Please ensure sit_adapter.py is available.")
    SiTAdapter = None

# Import dataset from training script and data utils
from train_sit_diffpath_v2 import ImageDataset, load_sit_adapter
from sit_diffpath_v2.utils.data_utils import UnifiedDataset


def compute_metrics(id_scores, ood_scores):
    """Compute OOD detection metrics"""
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])

    # AUROC
    auroc = roc_auc_score(y_true, y_score)

    # AUPR-Out
    aupr_out = average_precision_score(y_true, y_score)

    # FPR@95TPR
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx_95 = np.where(tpr >= 0.95)[0]
    fpr95 = fpr[idx_95[0]] if len(idx_95) > 0 else 1.0

    return {
        'auroc': float(auroc),
        'aupr_out': float(aupr_out),
        'fpr95': float(fpr95)
    }


def plot_score_distributions(id_scores, ood_scores, method_name, save_path):
    """Plot score distributions"""
    plt.figure(figsize=(10, 6))

    plt.hist(id_scores, bins=50, alpha=0.7, label='ID', density=True, color='blue')
    plt.hist(ood_scores, bins=50, alpha=0.7, label='OOD', density=True, color='red')

    plt.xlabel('OOD Score')
    plt.ylabel('Density')
    plt.title(f'Score Distribution - {method_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Score distribution plot saved: {save_path}")


def plot_roc_curves(results, save_path):
    """Plot ROC curves for all methods"""
    plt.figure(figsize=(10, 8))

    colors = ['blue', 'red', 'green', 'orange', 'purple']

    for i, (method, data) in enumerate(results.items()):
        if 'y_true' in data and 'y_score' in data:
            fpr, tpr, _ = roc_curve(data['y_true'], data['y_score'])
            auroc = data['metrics']['auroc']

            plt.plot(fpr, tpr, color=colors[i % len(colors)],
                    label=f'{method} (AUROC={auroc:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] ROC curves plot saved: {save_path}")


def evaluate_single_ood_dataset(ood_system, id_images, ood_images, ood_name, args, output_dir, vae=None):
    """Evaluate against a single OOD dataset"""
    print(f"\n[INFO] Evaluating against {ood_name}...")

    # Define individual methods first, then ensemble
    individual_methods = ["kde_1d", "gmm_basic"]
    if ood_system.use_geometric:
        individual_methods.append("gmm_hybrid")

    results = {}
    individual_scores = {}  # Cache for ensemble computation

    # Step 1: Compute individual methods first (avoid duplication)
    from tqdm import tqdm

    print("[INFO] Computing scores for all methods...")
    start_time = time.time()

    # Progress: Statistics extraction
    print("├── Extracting ID statistics...")
    id_scores_dict = ood_system._compute_individual_scores(id_images, args.space, vae, args.batch_size, show_progress=True)

    print("├── Extracting OOD statistics...")
    ood_scores_dict = ood_system._compute_individual_scores(ood_images, args.space, vae, args.batch_size, show_progress=True)

    extraction_time = time.time() - start_time
    print(f"└── Statistics extraction completed in {extraction_time:.2f}s")

    # Step 2: Process each individual method with progress bar
    print("\n[INFO] Processing individual methods:")

    method_progress = tqdm(individual_methods, desc="Methods",
                          bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}')

    for method in method_progress:
        if method in id_scores_dict and method in ood_scores_dict:
            method_progress.set_description(f"Processing {method}")

            id_scores = id_scores_dict[method]
            ood_scores = ood_scores_dict[method]

            # Store for ensemble
            individual_scores[method] = {
                'id_scores': id_scores,
                'ood_scores': ood_scores
            }

            # Compute metrics
            metrics = compute_metrics(id_scores, ood_scores)

            # Store results
            y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
            y_score = np.concatenate([id_scores, ood_scores])

            results[method] = {
                'id_scores': id_scores,
                'ood_scores': ood_scores,
                'y_true': y_true,
                'y_score': y_score,
                'metrics': metrics,
                'score_time': extraction_time / len(individual_methods)  # Distribute extraction time
            }

            # Clean output with results
            tqdm.write(f"✓ {method}: AUROC={metrics['auroc']:.4f}, "
                      f"AUPR={metrics['aupr_out']:.4f}, FPR95={metrics['fpr95']:.4f}")

            # Plot score distribution quietly
            plot_path = os.path.join(output_dir, f'{ood_name}_{method}_distribution.png')
            plot_score_distributions(id_scores, ood_scores, f'{method} - {ood_name}', plot_path)

            # Save individual results immediately
            individual_result_path = os.path.join(output_dir, f'{ood_name}_{method}_results.json')
            with open(individual_result_path, 'w') as f:
                json.dump({
                    'method': method,
                    'dataset': ood_name,
                    'metrics': metrics,
                    'score_time': results[method]['score_time'],
                    'id_scores_stats': {
                        'mean': float(np.mean(id_scores)),
                        'std': float(np.std(id_scores)),
                        'min': float(np.min(id_scores)),
                        'max': float(np.max(id_scores))
                    },
                    'ood_scores_stats': {
                        'mean': float(np.mean(ood_scores)),
                        'std': float(np.std(ood_scores)),
                        'min': float(np.min(ood_scores)),
                        'max': float(np.max(ood_scores))
                    }
                }, f, indent=2)
            tqdm.write(f"  → Results saved: {individual_result_path}")

    method_progress.close()

    # Step 3: Compute ensemble using cached individual scores
    if len(individual_scores) > 0:
        print("\n[INFO] Computing ensemble...")

        # Combine ensemble scores using weights
        ensemble_id_scores = np.zeros(len(id_images))
        ensemble_ood_scores = np.zeros(len(ood_images))

        weight_info = []
        for method, scores in individual_scores.items():
            weight = ood_system.ensemble_weights.get(method, 0.0)
            ensemble_id_scores += weight * scores['id_scores']
            ensemble_ood_scores += weight * scores['ood_scores']
            weight_info.append(f"{method}={weight}")

        print(f"├── Weights: {', '.join(weight_info)}")

        # Compute ensemble metrics
        ensemble_metrics = compute_metrics(ensemble_id_scores, ensemble_ood_scores)

        # Store ensemble results
        ensemble_y_true = np.concatenate([np.zeros(len(ensemble_id_scores)), np.ones(len(ensemble_ood_scores))])
        ensemble_y_score = np.concatenate([ensemble_id_scores, ensemble_ood_scores])

        results['ensemble'] = {
            'id_scores': ensemble_id_scores,
            'ood_scores': ensemble_ood_scores,
            'y_true': ensemble_y_true,
            'y_score': ensemble_y_score,
            'metrics': ensemble_metrics,
            'score_time': extraction_time  # Total extraction time
        }

        print(f"✓ ensemble: AUROC={ensemble_metrics['auroc']:.4f}, "
              f"AUPR={ensemble_metrics['aupr_out']:.4f}, FPR95={ensemble_metrics['fpr95']:.4f}")

        # Plot ensemble distribution quietly
        ensemble_plot_path = os.path.join(output_dir, f'{ood_name}_ensemble_distribution.png')
        plot_score_distributions(ensemble_id_scores, ensemble_ood_scores, f'ensemble - {ood_name}', ensemble_plot_path)

        # Save ensemble results immediately
        ensemble_result_path = os.path.join(output_dir, f'{ood_name}_ensemble_results.json')
        with open(ensemble_result_path, 'w') as f:
            json.dump({
                'method': 'ensemble',
                'dataset': ood_name,
                'metrics': ensemble_metrics,
                'weights': dict(ood_system.ensemble_weights),
                'score_time': results['ensemble']['score_time'],
                'id_scores_stats': {
                    'mean': float(np.mean(ensemble_id_scores)),
                    'std': float(np.std(ensemble_id_scores)),
                    'min': float(np.min(ensemble_id_scores)),
                    'max': float(np.max(ensemble_id_scores))
                },
                'ood_scores_stats': {
                    'mean': float(np.mean(ensemble_ood_scores)),
                    'std': float(np.std(ensemble_ood_scores)),
                    'min': float(np.min(ensemble_ood_scores)),
                    'max': float(np.max(ensemble_ood_scores))
                }
            }, f, indent=2)
        print(f"└── Results saved: {ensemble_result_path}")

    # Plot ROC curves comparison
    roc_path = os.path.join(output_dir, f'{ood_name}_roc_comparison.png')
    plot_roc_curves(results, roc_path)

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate SiT-DiffPath v2')

    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')

    # Data arguments
    parser.add_argument('--id_data_dir', type=str, required=True,
                       help='Directory containing ID test images or dataset root')
    parser.add_argument('--dataset_type', type=str, default='auto',
                       choices=['auto', 'images', 'cifar10', 'cifar100', 'svhn', 'dtd'],
                       help='Dataset type (auto will auto-detect)')
    parser.add_argument('--ood_data_dirs', type=str, required=True,
                       help='Directory(ies) containing OOD test images (comma-separated)')
    parser.add_argument('--ood_dataset_type', type=str, default='auto',
                       choices=['auto', 'images', 'cifar10', 'cifar100', 'svhn', 'dtd'],
                       help='OOD Dataset type (auto will auto-detect)')

    # Sampling arguments
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of test samples per dataset (default: use all data)')
    parser.add_argument('--sampling_strategy', type=str, default='equal',
                       choices=['equal', 'random', 'first'],
                       help='Sampling strategy')

    # Evaluation arguments
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size for evaluation')
    parser.add_argument('--space', type=str, default='latent',
                       choices=['pixel', 'latent'],
                       help='Processing space')

    # Output arguments
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for results')

    args = parser.parse_args()

    print("="*60)
    print("SiT-DiffPath v2 Evaluation")
    print("="*60)
    print(f"Model path: {args.model_path}")
    print(f"ID data dir: {args.id_data_dir}")
    print(f"OOD data dirs: {args.ood_data_dirs}")
    print(f"Max samples: {args.max_samples}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output dir: {args.output_dir}")
    print("="*60)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load SiT adapter
    print("[INFO] Loading SiT adapter...")
    sit_adapter = load_sit_adapter()

    # Load trained model
    print(f"[INFO] Loading trained model from {args.model_path}")
    # Initialize with all features enabled to match training config
    ood_system = SiTDiffPathV2(
        sit_adapter=sit_adapter,
        device=device,
        use_geometric=True,
        use_divergence=True,
        n_steps=20,  # Will be updated from saved config
        integration_method="heun"  # Will be updated from saved config
    )
    ood_system.load_model(args.model_path)

    print(f"[INFO] Model loaded successfully")
    model_info = ood_system.get_model_info()
    print(f"[INFO] Available methods: {model_info['available_methods']}")

    # Load VAE for latent space processing (same as SiT training)
    vae = None
    if args.space == 'latent':
        print("[INFO] Loading VAE for latent space processing...")
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()  # Same as SiT
        print("[INFO] VAE loaded successfully (sd-vae-ft-ema)")

    # Load ID test data
    print("[INFO] Loading ID test data...")
    id_dataset = UnifiedDataset(
        data_source=args.id_data_dir,
        dataset_type=args.dataset_type,
        train=False,  # Use test split for evaluation
        max_samples=args.max_samples,
        sampling_strategy=args.sampling_strategy,
        image_size=256
    )

    if len(id_dataset) == 0:
        raise ValueError(f"No ID test data found in {args.id_data_dir}")

    # Convert to tensor
    id_images = []
    id_loader = DataLoader(id_dataset, batch_size=args.batch_size, shuffle=False)
    for batch in id_loader:
        id_images.append(batch)
    id_images = torch.cat(id_images, dim=0)
    print(f"[INFO] ID test data shape: {id_images.shape}")

    # Parse OOD data directories
    ood_data_dirs = [d.strip() for d in args.ood_data_dirs.split(',')]
    print(f"[INFO] OOD datasets: {ood_data_dirs}")

    # Evaluate each OOD dataset
    all_results = {}

    for ood_data_dir in ood_data_dirs:
        ood_name = Path(ood_data_dir).name
        print(f"\n[INFO] Loading OOD dataset: {ood_name}")

        ood_dataset = UnifiedDataset(
            data_source=ood_data_dir,
            dataset_type=args.ood_dataset_type,
            train=False,  # Use test split for evaluation
            max_samples=args.max_samples,
            sampling_strategy=args.sampling_strategy,
            image_size=256
        )

        if len(ood_dataset) == 0:
            print(f"[WARNING] No OOD images found in {ood_data_dir}, skipping...")
            continue

        # Convert to tensor
        ood_images = []
        ood_loader = DataLoader(ood_dataset, batch_size=args.batch_size, shuffle=False)
        for batch in ood_loader:
            ood_images.append(batch)
        ood_images = torch.cat(ood_images, dim=0)
        print(f"[INFO] OOD test data shape: {ood_images.shape}")

        # Evaluate
        results = evaluate_single_ood_dataset(
            ood_system, id_images, ood_images, ood_name, args, args.output_dir, vae=vae
        )

        all_results[ood_name] = results

    # Summarize results
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)

    summary_results = {}

    for ood_name, ood_results in all_results.items():
        print(f"\n{ood_name}:")
        print("-" * 40)

        summary_results[ood_name] = {}

        for method, data in ood_results.items():
            if 'metrics' in data:
                metrics = data['metrics']
                print(f"  {method:12}: AUROC={metrics['auroc']:.4f}, "
                      f"AUPR={metrics['aupr_out']:.4f}, FPR95={metrics['fpr95']:.4f}")

                summary_results[ood_name][method] = metrics
            else:
                print(f"  {method:12}: ERROR - {data.get('error', 'Unknown error')}")

    # Save detailed results
    results_path = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for ood_name, ood_results in all_results.items():
            json_results[ood_name] = {}
            for method, data in ood_results.items():
                if 'metrics' in data:
                    json_results[ood_name][method] = {
                        'metrics': data['metrics'],
                        'score_time': data['score_time'],
                        'id_scores_mean': float(np.mean(data['id_scores'])),
                        'id_scores_std': float(np.std(data['id_scores'])),
                        'ood_scores_mean': float(np.mean(data['ood_scores'])),
                        'ood_scores_std': float(np.std(data['ood_scores']))
                    }
                else:
                    json_results[ood_name][method] = data

        json.dump({
            'args': vars(args),
            'model_info': model_info,
            'results': json_results,
            'summary': summary_results
        }, f, indent=2)

    print(f"\n[INFO] Detailed results saved to {results_path}")

    # Create summary table
    summary_path = os.path.join(args.output_dir, 'summary_table.txt')
    with open(summary_path, 'w') as f:
        f.write("SiT-DiffPath v2 Evaluation Summary\n")
        f.write("="*60 + "\n\n")

        f.write(f"Model: {args.model_path}\n")
        f.write(f"ID samples: {len(id_images)}\n")
        f.write(f"Configuration: geometric={ood_system.use_geometric}, "
                f"divergence={ood_system.use_divergence}\n\n")

        f.write("AUROC Results:\n")
        f.write("-"*60 + "\n")
        f.write(f"{'Dataset':<20} {'Ensemble':<10} {'KDE-1D':<10} {'GMM-Basic':<12} {'GMM-Hybrid':<12}\n")
        f.write("-"*60 + "\n")

        for ood_name, methods in summary_results.items():
            row = f"{ood_name:<20}"
            for method in ['ensemble', 'kde_1d', 'gmm_basic', 'gmm_hybrid']:
                if method in methods:
                    auroc = methods[method]['auroc']
                    row += f" {auroc:<9.4f}"
                else:
                    row += f" {'N/A':<9}"
            f.write(row + "\n")

    print(f"[INFO] Summary table saved to {summary_path}")

    print("\n" + "="*60)
    print("Evaluation completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()