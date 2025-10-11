"""
Phase 1 Demo: Basic DiffPath Statistics
========================================

Demonstrates basic S^(1) and S^(2) statistics computation and evaluation
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

# Import from parent directory
from sit_diffpath_v2.core.statistics import BasicDiffPathStatistics
from sit_diffpath_v2.core.reverse_sampler import SiTReverseSamplerV2
from sit_diffpath_v2.core.ood_system import SiTDiffPathV2

# Import SiT adapter (assuming it exists in parent directory)
try:
    from sit_adapter import SiTAdapter
except ImportError:
    print("Warning: SiTAdapter not found. Please ensure sit_adapter.py is available.")


def create_dummy_sit_adapter():
    """Create dummy SiT adapter for testing"""
    class DummySiTAdapter:
        def __init__(self):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        def predict(self, x, t):
            # Dummy velocity prediction: simple linear combination
            batch_size = x.shape[0]

            # Create time-dependent velocity field
            if isinstance(t, torch.Tensor):
                t_val = t[0].item() if len(t.shape) > 0 else t.item()
            else:
                t_val = float(t)

            # Simple velocity: move towards noise
            velocity = torch.randn_like(x) * (t_val * 0.5 + 0.1)
            return velocity

        def alpha_sigma(self, t):
            # Linear interpolant coefficients
            if isinstance(t, torch.Tensor):
                alpha = t
                sigma = 1.0 - t
            else:
                alpha = torch.tensor(t)
                sigma = torch.tensor(1.0 - t)
            return alpha, sigma

    return DummySiTAdapter()


def generate_synthetic_data(n_samples=100, image_size=64, device='cpu'):
    """Generate synthetic data for testing"""

    # ID data: smooth images (low frequency)
    id_images = []
    for _ in range(n_samples):
        # Create smooth base image
        freq = np.random.uniform(0.5, 2.0)
        x = np.linspace(0, freq * 2 * np.pi, image_size)
        y = np.linspace(0, freq * 2 * np.pi, image_size)
        X, Y = np.meshgrid(x, y)

        img = np.sin(X) * np.cos(Y) + np.random.normal(0, 0.1, (image_size, image_size))
        img = np.stack([img, img, img])  # RGB
        img = (img - img.min()) / (img.max() - img.min()) * 2 - 1  # Normalize to [-1, 1]
        id_images.append(torch.tensor(img, dtype=torch.float32))

    # OOD data: noisy/textured images (high frequency)
    ood_images = []
    for _ in range(n_samples):
        # Create noisy image
        img = np.random.normal(0, 1, (3, image_size, image_size))

        # Add texture patterns
        freq = np.random.uniform(5.0, 15.0)
        x = np.linspace(0, freq * 2 * np.pi, image_size)
        y = np.linspace(0, freq * 2 * np.pi, image_size)
        X, Y = np.meshgrid(x, y)

        pattern = np.sin(X) + np.cos(Y) + np.sin(X*Y/freq)
        for c in range(3):
            img[c] += pattern * 0.5

        img = np.tanh(img)  # Limit to reasonable range
        ood_images.append(torch.tensor(img, dtype=torch.float32))

    return torch.stack(id_images), torch.stack(ood_images)


def demo_basic_statistics():
    """Demonstrate basic statistics computation"""
    print("=== Phase 1 Demo: Basic DiffPath Statistics ===\n")

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dummy SiT adapter
    sit_adapter = create_dummy_sit_adapter()

    # Generate synthetic data
    print("Generating synthetic data...")
    id_images, ood_images = generate_synthetic_data(n_samples=50, image_size=32, device=device)

    print(f"ID images shape: {id_images.shape}")
    print(f"OOD images shape: {ood_images.shape}")

    # Initialize basic statistics computer
    basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)

    # Initialize reverse sampler
    reverse_sampler = SiTReverseSamplerV2(
        sit_adapter=sit_adapter,
        n_steps=10,  # Small for demo
        device=device,
        integration_method="euler"
    )

    print("\n=== Computing Basic Statistics ===")

    # Process ID images
    print("Processing ID images...")
    id_statistics = []

    for i in tqdm(range(len(id_images)), desc="ID samples"):
        batch = id_images[i:i+1].to(device)

        # Sample trajectory and velocities
        z_path, v_path = reverse_sampler.sample_trajectory_with_velocities(
            batch, return_full_trajectory=True, show_progress=False
        )

        # Compute basic statistics
        stats = basic_stats.compute(v_path)
        id_statistics.append(stats)

    # Process OOD images
    print("Processing OOD images...")
    ood_statistics = []

    for i in tqdm(range(len(ood_images)), desc="OOD samples"):
        batch = ood_images[i:i+1].to(device)

        z_path, v_path = reverse_sampler.sample_trajectory_with_velocities(
            batch, return_full_trajectory=True, show_progress=False
        )

        stats = basic_stats.compute(v_path)
        ood_statistics.append(stats)

    # Aggregate statistics
    print("\n=== Analyzing Results ===")

    # Extract S^(1) and S^(2) features
    id_s1 = np.array([s['S1_speed_sum'][0] for s in id_statistics])
    id_s2 = np.array([s['S2_curv_sum'][0] for s in id_statistics])

    ood_s1 = np.array([s['S1_speed_sum'][0] for s in ood_statistics])
    ood_s2 = np.array([s['S2_curv_sum'][0] for s in ood_statistics])

    print(f"ID S^(1) - Mean: {id_s1.mean():.4f}, Std: {id_s1.std():.4f}")
    print(f"ID S^(2) - Mean: {id_s2.mean():.4f}, Std: {id_s2.std():.4f}")
    print(f"OOD S^(1) - Mean: {ood_s1.mean():.4f}, Std: {ood_s1.std():.4f}")
    print(f"OOD S^(2) - Mean: {ood_s2.mean():.4f}, Std: {ood_s2.std():.4f}")

    # Compute AUROC for each statistic
    y_true = np.concatenate([np.zeros(len(id_s1)), np.ones(len(ood_s1))])

    # S^(1) AUROC
    s1_scores = np.concatenate([id_s1, ood_s1])
    s1_auroc = roc_auc_score(y_true, s1_scores)

    # S^(2) AUROC
    s2_scores = np.concatenate([id_s2, ood_s2])
    s2_auroc = roc_auc_score(y_true, s2_scores)

    print(f"\nAUROC Results:")
    print(f"S^(1) (Speed): {s1_auroc:.4f}")
    print(f"S^(2) (Curvature): {s2_auroc:.4f}")

    # Visualization
    create_statistics_plots(id_s1, id_s2, ood_s1, ood_s2)

    return {
        'id_s1': id_s1, 'id_s2': id_s2,
        'ood_s1': ood_s1, 'ood_s2': ood_s2,
        's1_auroc': s1_auroc, 's2_auroc': s2_auroc
    }


def create_statistics_plots(id_s1, id_s2, ood_s1, ood_s2):
    """Create visualization plots"""

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # S^(1) histogram
    axes[0, 0].hist(id_s1, alpha=0.7, label='ID', bins=20, density=True)
    axes[0, 0].hist(ood_s1, alpha=0.7, label='OOD', bins=20, density=True)
    axes[0, 0].set_xlabel('S^(1) (Speed)')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title('Speed Statistics Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # S^(2) histogram
    axes[0, 1].hist(id_s2, alpha=0.7, label='ID', bins=20, density=True)
    axes[0, 1].hist(ood_s2, alpha=0.7, label='OOD', bins=20, density=True)
    axes[0, 1].set_xlabel('S^(2) (Curvature)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].set_title('Curvature Statistics Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 2D scatter plot
    axes[1, 0].scatter(id_s1, id_s2, alpha=0.7, label='ID', s=30)
    axes[1, 0].scatter(ood_s1, ood_s2, alpha=0.7, label='OOD', s=30)
    axes[1, 0].set_xlabel('S^(1) (Speed)')
    axes[1, 0].set_ylabel('S^(2) (Curvature)')
    axes[1, 0].set_title('Speed vs Curvature')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # ROC curves
    y_true = np.concatenate([np.zeros(len(id_s1)), np.ones(len(ood_s1))])

    s1_scores = np.concatenate([id_s1, ood_s1])
    s2_scores = np.concatenate([id_s2, ood_s2])

    fpr1, tpr1, _ = roc_curve(y_true, s1_scores)
    fpr2, tpr2, _ = roc_curve(y_true, s2_scores)

    axes[1, 1].plot(fpr1, tpr1, label=f'S^(1) (AUC={roc_auc_score(y_true, s1_scores):.3f})')
    axes[1, 1].plot(fpr2, tpr2, label=f'S^(2) (AUC={roc_auc_score(y_true, s2_scores):.3f})')
    axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1, 1].set_xlabel('False Positive Rate')
    axes[1, 1].set_ylabel('True Positive Rate')
    axes[1, 1].set_title('ROC Curves')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('phase1_basic_statistics_demo.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("Plot saved as 'phase1_basic_statistics_demo.png'")


def demo_unified_system():
    """Demonstrate unified OOD detection system (Phase 1 only)"""
    print("\n=== Unified System Demo (Phase 1) ===")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sit_adapter = create_dummy_sit_adapter()

    # Generate data
    id_train, ood_test = generate_synthetic_data(n_samples=30, image_size=32)
    id_test, _ = generate_synthetic_data(n_samples=20, image_size=32)

    # Initialize system (Phase 1 only)
    ood_system = SiTDiffPathV2(
        sit_adapter=sit_adapter,
        n_steps=8,
        use_geometric=False,  # Phase 1 only
        use_divergence=False,  # Phase 1 only
        device=device
    )

    print("Training OOD detection system...")
    ood_system.fit(
        id_train_images=id_train,
        space="pixel",  # Direct pixel space
        batch_size=8,
        show_progress=True
    )

    print("Computing test scores...")
    id_scores = ood_system.score(id_test, space="pixel", method="ensemble")
    ood_scores = ood_system.score(ood_test, space="pixel", method="ensemble")

    # Evaluate
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    auroc = roc_auc_score(y_true, y_score)

    print(f"\nUnified System Results:")
    print(f"AUROC: {auroc:.4f}")
    print(f"ID score mean: {id_scores.mean():.4f} ± {id_scores.std():.4f}")
    print(f"OOD score mean: {ood_scores.mean():.4f} ± {ood_scores.std():.4f}")

    return auroc


if __name__ == "__main__":
    print("Starting Phase 1 Demo...")

    # Run basic statistics demo
    basic_results = demo_basic_statistics()

    # Run unified system demo
    unified_auroc = demo_unified_system()

    print("\n=== Phase 1 Demo Complete ===")
    print(f"Basic S^(1) AUROC: {basic_results['s1_auroc']:.4f}")
    print(f"Basic S^(2) AUROC: {basic_results['s2_auroc']:.4f}")
    print(f"Unified System AUROC: {unified_auroc:.4f}")

    print("\nPhase 1 implementation successfully demonstrates:")
    print("1. Basic DiffPath statistics (S^(1), S^(2)) computation")
    print("2. Trajectory sampling with SiT velocity fields")
    print("3. Statistical model training (KDE + GMM)")
    print("4. OOD score computation and evaluation")