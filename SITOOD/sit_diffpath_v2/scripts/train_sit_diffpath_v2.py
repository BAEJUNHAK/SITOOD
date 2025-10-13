#!/usr/bin/env python3
"""
Training script for SiT-DiffPath v2
====================================

Usage:
!python sit_diffpath_v2/scripts/train_sit_diffpath_v2.py \
    --id_data_dir "/content/drive/MyDrive/PIL개인연구/SiT/splits/imagenet_in_k3" \
    --max_samples 1000 \
    --sampling_strategy equal \
    --output_dir "./runs/sit_diffpath_v2_balanced" \
    --batch_size 4 \
    --use_geometric True \
    --use_divergence False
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import json


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM (same as SiT).
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

# Import SiT-DiffPath v2
from sit_diffpath_v2.core.ood_system import SiTDiffPathV2
from sit_diffpath_v2.utils.balanced_sampling import (
    smart_sampling, analyze_class_distribution, get_class_distribution_summary
)
from sit_diffpath_v2.utils.data_utils import UnifiedDataset, create_dataloader

# Import utilities (assuming they exist)
try:
    from sit_adapter import SiTAdapter
    print("[INFO] SiTAdapter imported successfully")
except ImportError:
    print("[WARNING] SiTAdapter not found. Please ensure sit_adapter.py is available.")
    SiTAdapter = None


class ImageDataset(Dataset):
    """
    [DEPRECATED] Simple image dataset for training
    Use UnifiedDataset from sit_diffpath_v2.utils.data_utils instead
    This class is kept for backward compatibility with evaluate_sit_diffpath_v2.py
    """

    def __init__(self, data_dir, max_samples=None, sampling_strategy="equal", transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform or transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),  # Same as SiT
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1, 1] same as SiT
        ])
        # SiT uses 3-channel RGB (VAE will convert to 4-channel latent)
        self.to_4channel = False

        # Collect image paths
        self.image_paths = []
        if self.data_dir.is_dir():
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPEG', '*.JPG', '*.PNG']:
                self.image_paths.extend(list(self.data_dir.rglob(ext)))

        print(f"[INFO] Found {len(self.image_paths)} images in {data_dir}")

        # Analyze class distribution before sampling
        if len(self.image_paths) > 0:
            original_summary = get_class_distribution_summary(self.image_paths)
            print(f"[INFO] Original distribution: {original_summary}")

        # Apply smart sampling (클래스별 균등 샘플링)
        if max_samples and len(self.image_paths) > max_samples:
            print(f"[INFO] Applying smart sampling: {len(self.image_paths)} → {max_samples}")
            print(f"[INFO] Sampling strategy: {sampling_strategy}")

            self.image_paths = smart_sampling(
                image_paths=self.image_paths,
                max_samples=max_samples,
                sampling_strategy=sampling_strategy,
                random_seed=42
            )

            # Analyze distribution after sampling
            if len(self.image_paths) > 0:
                sampled_summary = get_class_distribution_summary(self.image_paths)
                print(f"[INFO] Sampled distribution: {sampled_summary}")

        print(f"[INFO] Using {len(self.image_paths)} images after sampling")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            
            # SiT uses 3-channel RGB (VAE will handle 3→4 channel conversion)
            return image
        except Exception as e:
            print(f"[WARNING] Failed to load {img_path}: {e}")
            # Return a dummy image (3채널 RGB)
            return torch.zeros(3, 256, 256)


def load_sit_adapter():
    """Load SiT adapter - modify this based on your setup"""
    if SiTAdapter is None:
        print("[WARNING] Creating dummy SiT adapter for testing")

        class DummySiTAdapter:
            def __init__(self):
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            def predict(self, x, t):
                # Dummy velocity prediction
                return torch.randn_like(x) * 0.1

            def alpha_sigma(self, t):
                if isinstance(t, torch.Tensor):
                    alpha = t
                    sigma = 1.0 - t
                else:
                    alpha = torch.tensor(t)
                    sigma = torch.tensor(1.0 - t)
                return alpha, sigma

        return DummySiTAdapter()
    else:
        # Load your actual SiT adapter here
        print("[INFO] Loading actual SiT adapter...")
        # Modify this based on your SiT setup
        return SiTAdapter()


def main():
    parser = argparse.ArgumentParser(description='Train SiT-DiffPath v2')

    # Data arguments
    parser.add_argument('--id_data_dir', type=str, required=True,
                       help='Directory containing ID training images or dataset root')
    parser.add_argument('--dataset_type', type=str, default='auto',
                       choices=['auto', 'images', 'cifar10', 'cifar100', 'svhn', 'dtd'],
                       help='Dataset type (auto will auto-detect)')
    parser.add_argument('--val_data_dir', type=str, default=None,
                       help='Directory containing validation images (optional)')
    parser.add_argument('--ood_val_data_dir', type=str, default=None,
                       help='Directory containing OOD validation images (optional)')

    # Sampling arguments
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of training samples (default: use all data)')
    parser.add_argument('--max_val_samples', type=int, default=None,
                       help='Maximum number of validation samples (default: use all data)')
    parser.add_argument('--sampling_strategy', type=str, default='equal',
                       choices=['equal', 'random', 'first'],
                       help='Sampling strategy')

    # Model arguments
    parser.add_argument('--n_steps', type=int, default=20,
                       help='Number of diffusion steps')
    parser.add_argument('--integration_method', type=str, default='heun',
                       choices=['euler', 'heun', 'rk4'],
                       help='Integration method')
    parser.add_argument('--use_geometric', type=str, default='True',
                       help='Use geometric statistics (Phase 2)')
    parser.add_argument('--use_divergence', type=str, default='False',
                       help='Use Hutchinson divergence (expensive)')
    parser.add_argument('--divergence_n_probes', type=int, default=2,
                       help='Number of probes for divergence estimation')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--space', type=str, default='latent',
                       choices=['pixel', 'latent'],
                       help='Processing space')

    # Output arguments
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--save_name', type=str, default='sit_diffpath_v2_model.pkl',
                       help='Model save name')

    args = parser.parse_args()

    # Parse boolean arguments
    use_geometric = args.use_geometric.lower() == 'true'
    use_divergence = args.use_divergence.lower() == 'true'

    print("="*60)
    print("SiT-DiffPath v2 Training")
    print("="*60)
    print(f"ID data dir: {args.id_data_dir}")
    print(f"Max samples: {args.max_samples}")
    print(f"Batch size: {args.batch_size}")
    print(f"N steps: {args.n_steps}")
    print(f"Use geometric: {use_geometric}")
    print(f"Use divergence: {use_divergence}")
    print(f"Output dir: {args.output_dir}")
    print("="*60)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")

    # Load SiT adapter
    print("[INFO] Loading SiT adapter...")
    sit_adapter = load_sit_adapter()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load training data
    print("[INFO] Loading training data...")
    train_dataset = UnifiedDataset(
        data_source=args.id_data_dir,
        dataset_type=args.dataset_type,
        train=True,
        max_samples=args.max_samples,
        sampling_strategy=args.sampling_strategy,
        image_size=256  # SiT uses 256x256
    )

    if len(train_dataset) == 0:
        raise ValueError(f"No training data found in {args.id_data_dir}")

    # Convert to tensor for training
    print("[INFO] Converting training data to tensor...")
    train_images = []
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)

    for batch in train_loader:
        train_images.append(batch)

    train_images = torch.cat(train_images, dim=0)
    print(f"[INFO] Training data shape: {train_images.shape}")

    # Load validation data (optional)
    val_images = None
    ood_val_images = None

    if args.val_data_dir:
        print("[INFO] Loading validation data...")
        val_dataset = ImageDataset(
            args.val_data_dir,
            max_samples=args.max_val_samples,
            sampling_strategy=args.sampling_strategy
        )

        if len(val_dataset) > 0:
            val_images = []
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
            for batch in val_loader:
                val_images.append(batch)
            val_images = torch.cat(val_images, dim=0)
            print(f"[INFO] Validation data shape: {val_images.shape}")

    if args.ood_val_data_dir:
        print("[INFO] Loading OOD validation data...")
        ood_val_dataset = ImageDataset(
            args.ood_val_data_dir,
            max_samples=args.max_val_samples,
            sampling_strategy=args.sampling_strategy
        )

        if len(ood_val_dataset) > 0:
            ood_val_images = []
            ood_val_loader = DataLoader(ood_val_dataset, batch_size=args.batch_size, shuffle=False)
            for batch in ood_val_loader:
                ood_val_images.append(batch)
            ood_val_images = torch.cat(ood_val_images, dim=0)
            print(f"[INFO] OOD validation data shape: {ood_val_images.shape}")

    # Load VAE for latent space processing (same as SiT training)
    vae = None
    if args.space == 'latent':
        print("[INFO] Loading VAE for latent space processing...")
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device).eval()  # Same as SiT
        print("[INFO] VAE loaded successfully (sd-vae-ft-ema)")

    # Initialize OOD detection system
    print("[INFO] Initializing SiT-DiffPath v2 system...")
    ood_system = SiTDiffPathV2(
        sit_adapter=sit_adapter,
        n_steps=args.n_steps,
        integration_method=args.integration_method,
        use_geometric=use_geometric,
        use_divergence=use_divergence,
        divergence_n_probes=args.divergence_n_probes,
        device=device
    )

    # Training
    print("[INFO] Starting training...")
    start_time = time.time()

    ood_system.fit(
        id_train_images=train_images,
        id_val_images=val_images,
        ood_val_images=ood_val_images,
        space=args.space,
        vae=vae,  # VAE for latent space, None for pixel space
        batch_size=args.batch_size,
        show_progress=True
    )

    training_time = time.time() - start_time
    print(f"[INFO] Training completed in {training_time:.2f} seconds")

    # Save model
    model_path = os.path.join(args.output_dir, args.save_name)
    print(f"[INFO] Saving model to {model_path}")
    ood_system.save_model(model_path)

    # Save training configuration
    config = {
        'args': vars(args),
        'training_time': training_time,
        'training_samples': len(train_images),
        'val_samples': len(val_images) if val_images is not None else 0,
        'ood_val_samples': len(ood_val_images) if ood_val_images is not None else 0,
        'model_info': ood_system.get_model_info()
    }

    config_path = os.path.join(args.output_dir, 'training_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"[INFO] Training configuration saved to {config_path}")

    # Print summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"Model saved: {model_path}")
    print(f"Training samples: {len(train_images)}")
    print(f"Training time: {training_time:.2f}s")
    print(f"Configuration: {use_geometric=}, {use_divergence=}")

    if ood_system.is_fitted:
        model_info = ood_system.get_model_info()
        print(f"Available methods: {model_info['available_methods']}")
        print(f"Ensemble weights: {model_info.get('ensemble_weights', 'N/A')}")

    print("="*60)
    print("Training completed successfully!")


if __name__ == "__main__":
    main()