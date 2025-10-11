#!/usr/bin/env python3
"""
Quick test script for SiT-DiffPath v2
=====================================

Usage:
!python sit_diffpath_v2/scripts/quick_test.py \
    --data_dir "/content/drive/MyDrive/PIL개인연구/SiT/splits/imagenet_in_k3" \
    --max_samples 100 \
    --test_phases "1,2" \
    --test_divergence False
"""

import os
import sys
import argparse
import time
from pathlib import Path

# Add parent directories to path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir.parent.parent))
sys.path.append(str(current_dir.parent.parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

# Import SiT-DiffPath v2
from sit_diffpath_v2.core.ood_system import SiTDiffPathV2
from sit_diffpath_v2.core.statistics import BasicDiffPathStatistics, SiTGeometricStatistics, HutchinsonDivergence
from sit_diffpath_v2.core.reverse_sampler import SiTReverseSamplerV2

# Import utilities
from train_sit_diffpath_v2 import ImageDataset, load_sit_adapter


def generate_synthetic_data(n_samples=50, image_size=64):
    """Generate synthetic test data"""
    print(f"[INFO] Generating {n_samples} synthetic images ({image_size}x{image_size})")

    # ID data: smooth patterns
    id_images = []
    for _ in range(n_samples):
        freq = np.random.uniform(0.5, 2.0)
        x = np.linspace(0, freq * 2 * np.pi, image_size)
        y = np.linspace(0, freq * 2 * np.pi, image_size)
        X, Y = np.meshgrid(x, y)

        img = np.sin(X) * np.cos(Y) + np.random.normal(0, 0.1, (image_size, image_size))
        img = np.stack([img, img, img])  # RGB
        img = (img - img.min()) / (img.max() - img.min()) * 2 - 1  # [-1, 1]
        id_images.append(torch.tensor(img, dtype=torch.float32))

    # OOD data: noisy patterns
    ood_images = []
    for _ in range(n_samples):
        img = np.random.normal(0, 1, (3, image_size, image_size))
        freq = np.random.uniform(5.0, 15.0)
        x = np.linspace(0, freq * 2 * np.pi, image_size)
        y = np.linspace(0, freq * 2 * np.pi, image_size)
        X, Y = np.meshgrid(x, y)

        pattern = np.sin(X) + np.cos(Y)
        for c in range(3):
            img[c] += pattern * 0.5

        img = np.tanh(img)
        ood_images.append(torch.tensor(img, dtype=torch.float32))

    return torch.stack(id_images), torch.stack(ood_images)


def test_phase1(sit_adapter, id_images, ood_images, device):
    """Test Phase 1: Basic DiffPath statistics"""
    print("\n" + "="*50)
    print("Testing Phase 1: Basic DiffPath Statistics")
    print("="*50)

    basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)
    reverse_sampler = SiTReverseSamplerV2(
        sit_adapter=sit_adapter,
        n_steps=10,
        device=device,
        integration_method="euler"
    )

    # Process small batches
    def process_batch(images, name):
        stats_list = []
        for i in range(len(images)):
            batch = images[i:i+1].to(device)
            z_path, v_path = reverse_sampler.sample_trajectory_with_velocities(
                batch, return_full_trajectory=True, show_progress=False
            )
            stats = basic_stats.compute(v_path)
            stats_list.append(stats)
        return stats_list

    print("[INFO] Processing ID images...")
    id_stats = process_batch(id_images[:20], "ID")

    print("[INFO] Processing OOD images...")
    ood_stats = process_batch(ood_images[:20], "OOD")

    # Extract features
    id_s1 = np.array([s['S1_speed_sum'][0] for s in id_stats])
    id_s2 = np.array([s['S2_curv_sum'][0] for s in id_stats])
    ood_s1 = np.array([s['S1_speed_sum'][0] for s in ood_stats])
    ood_s2 = np.array([s['S2_curv_sum'][0] for s in ood_stats])

    # Compute AUROC
    y_true = np.concatenate([np.zeros(len(id_s1)), np.ones(len(ood_s1))])
    s1_scores = np.concatenate([id_s1, ood_s1])
    s2_scores = np.concatenate([id_s2, ood_s2])

    s1_auroc = roc_auc_score(y_true, s1_scores)
    s2_auroc = roc_auc_score(y_true, s2_scores)

    print(f"[RESULT] Phase 1 - S^(1) AUROC: {s1_auroc:.4f}")
    print(f"[RESULT] Phase 1 - S^(2) AUROC: {s2_auroc:.4f}")

    return {'s1_auroc': s1_auroc, 's2_auroc': s2_auroc}


def test_phase2(sit_adapter, id_images, ood_images, device):
    """Test Phase 2: SiT-specific geometric statistics"""
    print("\n" + "="*50)
    print("Testing Phase 2: SiT-Specific Geometric Statistics")
    print("="*50)

    basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)
    geometric_stats = SiTGeometricStatistics(eps=1e-10)
    reverse_sampler = SiTReverseSamplerV2(
        sit_adapter=sit_adapter,
        n_steps=15,
        device=device,
        integration_method="heun"
    )

    # Process small batches
    def process_batch(images, name):
        basic_list = []
        geometric_list = []
        for i in range(len(images)):
            batch = images[i:i+1].to(device)
            z_path, v_path = reverse_sampler.sample_trajectory_with_velocities(
                batch, return_full_trajectory=True, show_progress=False
            )
            basic_result = basic_stats.compute(v_path)
            geometric_result = geometric_stats.compute(z_path, v_path)
            basic_list.append(basic_result)
            geometric_list.append(geometric_result)
        return basic_list, geometric_list

    print("[INFO] Processing ID images...")
    id_basic, id_geometric = process_batch(id_images[:20], "ID")

    print("[INFO] Processing OOD images...")
    ood_basic, ood_geometric = process_batch(ood_images[:20], "OOD")

    # Extract features
    features = {}

    # Basic features
    features['id_S2'] = np.array([s['S2_curv_sum'][0] for s in id_basic])
    features['ood_S2'] = np.array([s['S2_curv_sum'][0] for s in ood_basic])

    # Geometric features
    features['id_L'] = np.array([s['L_path_length'][0] for s in id_geometric])
    features['id_eta'] = np.array([s['eta_straightness'][0] for s in id_geometric])
    features['id_kappa'] = np.array([s['kappa_normalized_mean'][0] for s in id_geometric])

    features['ood_L'] = np.array([s['L_path_length'][0] for s in ood_geometric])
    features['ood_eta'] = np.array([s['eta_straightness'][0] for s in ood_geometric])
    features['ood_kappa'] = np.array([s['kappa_normalized_mean'][0] for s in ood_geometric])

    # Compute AUROC
    y_true = np.concatenate([np.zeros(len(features['id_S2'])), np.ones(len(features['ood_S2']))])

    aurocs = {}
    for feature_name in ['S2', 'L', 'eta', 'kappa']:
        scores = np.concatenate([features[f'id_{feature_name}'], features[f'ood_{feature_name}']])
        aurocs[feature_name] = roc_auc_score(y_true, scores)

    print(f"[RESULT] Phase 2 - S^(2) (Basic): {aurocs['S2']:.4f}")
    print(f"[RESULT] Phase 2 - L (Path Length): {aurocs['L']:.4f}")
    print(f"[RESULT] Phase 2 - η (Straightness): {aurocs['eta']:.4f}")
    print(f"[RESULT] Phase 2 - κ̄ (Curvature): {aurocs['kappa']:.4f}")

    return aurocs


def test_divergence(sit_adapter, id_images, ood_images, device):
    """Test Hutchinson divergence computation"""
    print("\n" + "="*50)
    print("Testing Hutchinson Divergence")
    print("="*50)

    hutch_div = HutchinsonDivergence(n_probes=2, probe_distribution="rademacher")
    reverse_sampler = SiTReverseSamplerV2(
        sit_adapter=sit_adapter,
        n_steps=8,  # Fewer steps for efficiency
        device=device,
        integration_method="euler"
    )

    # Process very small batches
    def process_batch(images, name):
        div_list = []
        for i in range(min(5, len(images))):  # Only 5 samples for speed
            try:
                batch = images[i:i+1].to(device)
                z_path, v_path = reverse_sampler.sample_trajectory_with_velocities(
                    batch, return_full_trajectory=True, show_progress=False
                )
                t_sequence = torch.linspace(0.1, 0.9, len(z_path), device=device)
                div_result = hutch_div.compute(sit_adapter, z_path, t_sequence)
                div_list.append(div_result)
                print(f"[INFO] Processed {name} sample {i+1}/5")
            except Exception as e:
                print(f"[WARNING] Failed to process {name} sample {i+1}: {e}")
        return div_list

    print("[INFO] Processing ID images...")
    id_div = process_batch(id_images, "ID")

    print("[INFO] Processing OOD images...")
    ood_div = process_batch(ood_images, "OOD")

    if len(id_div) > 0 and len(ood_div) > 0:
        # Extract features
        id_div_mean = np.array([s['divergence_mean'][0] for s in id_div])
        ood_div_mean = np.array([s['divergence_mean'][0] for s in ood_div])

        # Compute AUROC
        y_true = np.concatenate([np.zeros(len(id_div_mean)), np.ones(len(ood_div_mean))])
        div_scores = np.concatenate([id_div_mean, ood_div_mean])
        div_auroc = roc_auc_score(y_true, div_scores)

        print(f"[RESULT] Divergence AUROC: {div_auroc:.4f}")
        return {'divergence_auroc': div_auroc}
    else:
        print("[WARNING] Divergence computation failed")
        return {'divergence_auroc': 0.0}


def test_unified_system(sit_adapter, id_images, ood_images, device, use_geometric=True, use_divergence=False):
    """Test unified OOD detection system"""
    print("\n" + "="*50)
    print(f"Testing Unified System (geometric={use_geometric}, divergence={use_divergence})")
    print("="*50)

    # Small dataset for testing
    id_train = id_images[:15]
    id_test = id_images[15:25]
    ood_test = ood_images[:10]

    ood_system = SiTDiffPathV2(
        sit_adapter=sit_adapter,
        n_steps=12,
        use_geometric=use_geometric,
        use_divergence=use_divergence,
        device=device
    )

    print("[INFO] Training unified system...")
    start_time = time.time()

    ood_system.fit(
        id_train_images=id_train,
        space="pixel",
        batch_size=2,
        show_progress=True
    )

    training_time = time.time() - start_time

    print(f"[INFO] Training completed in {training_time:.2f}s")

    print("[INFO] Computing test scores...")
    id_scores = ood_system.score(id_test, space="pixel", method="ensemble")
    ood_scores = ood_system.score(ood_test, space="pixel", method="ensemble")

    # Evaluate
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    auroc = roc_auc_score(y_true, y_score)

    print(f"[RESULT] Unified System AUROC: {auroc:.4f}")
    print(f"[INFO] Training time: {training_time:.2f}s")

    return {'unified_auroc': auroc, 'training_time': training_time}


def main():
    parser = argparse.ArgumentParser(description='Quick test for SiT-DiffPath v2')

    parser.add_argument('--data_dir', type=str, default=None,
                       help='Real data directory (optional)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples for real data (default: use all data)')
    parser.add_argument('--test_phases', type=str, default='1,2',
                       help='Phases to test (comma-separated)')
    parser.add_argument('--test_divergence', type=str, default='False',
                       help='Test divergence computation (slow)')
    parser.add_argument('--use_synthetic', type=str, default='True',
                       help='Use synthetic data')

    args = parser.parse_args()

    test_phases = [int(p) for p in args.test_phases.split(',')]
    test_divergence = args.test_divergence.lower() == 'true'
    use_synthetic = args.use_synthetic.lower() == 'true'

    print("="*60)
    print("SiT-DiffPath v2 Quick Test")
    print("="*60)
    print(f"Test phases: {test_phases}")
    print(f"Test divergence: {test_divergence}")
    print(f"Use synthetic: {use_synthetic}")
    print("="*60)

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    sit_adapter = load_sit_adapter()

    # Load data
    if use_synthetic:
        print("[INFO] Using synthetic data...")
        id_images, ood_images = generate_synthetic_data(n_samples=30, image_size=32)
    else:
        if args.data_dir is None:
            raise ValueError("--data_dir required when not using synthetic data")

        print(f"[INFO] Loading real data from {args.data_dir}")
        dataset = ImageDataset(args.data_dir, max_samples=args.max_samples)

        if len(dataset) < 20:
            print("[WARNING] Not enough real data, falling back to synthetic")
            id_images, ood_images = generate_synthetic_data(n_samples=30, image_size=32)
        else:
            # Split into ID and OOD
            images = []
            loader = DataLoader(dataset, batch_size=4, shuffle=False)
            for batch in loader:
                images.append(batch)
            all_images = torch.cat(images, dim=0)

            split_point = len(all_images) // 2
            id_images = all_images[:split_point]
            ood_images = all_images[split_point:]

    print(f"[INFO] Data loaded: ID={id_images.shape}, OOD={ood_images.shape}")

    # Run tests
    results = {}

    if 1 in test_phases:
        results['phase1'] = test_phase1(sit_adapter, id_images, ood_images, device)

    if 2 in test_phases:
        results['phase2'] = test_phase2(sit_adapter, id_images, ood_images, device)

    if test_divergence:
        results['divergence'] = test_divergence(sit_adapter, id_images, ood_images, device)

    # Test unified systems
    results['unified_basic'] = test_unified_system(
        sit_adapter, id_images, ood_images, device, use_geometric=False, use_divergence=False
    )

    if 2 in test_phases:
        results['unified_geometric'] = test_unified_system(
            sit_adapter, id_images, ood_images, device, use_geometric=True, use_divergence=False
        )

    # Print summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    for test_name, test_results in results.items():
        print(f"\n{test_name}:")
        for metric, value in test_results.items():
            if 'auroc' in metric:
                print(f"  {metric}: {value:.4f}")
            elif 'time' in metric:
                print(f"  {metric}: {value:.2f}s")

    print("\n" + "="*60)
    print("Quick test completed!")
    print("="*60)


if __name__ == "__main__":
    main()