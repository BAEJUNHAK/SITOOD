#!/usr/bin/env python3
"""
Unified data loading utilities for SiT-DiffPath v2
Supports both image files and torchvision datasets
"""

from pathlib import Path
from typing import Optional, Union, List
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from PIL import Image
import numpy as np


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


class UnifiedDataset(Dataset):
    """
    Unified dataset that supports both:
    1. Image files from directories (for Google Drive data)
    2. Torchvision datasets (CIFAR-10/100, SVHN, DTD)
    """
    
    def __init__(
        self, 
        data_source: Union[str, Path],
        dataset_type: str = 'auto',  # 'auto', 'images', 'cifar10', 'cifar100', 'svhn', 'dtd'
        train: bool = True,
        max_samples: Optional[int] = None,
        sampling_strategy: str = 'equal',
        image_size: int = 256,
        transform=None
    ):
        """
        Args:
            data_source: Directory path for images, or root for torchvision datasets
            dataset_type: Type of dataset ('auto' will auto-detect)
            train: For torchvision datasets, whether to use train split
            max_samples: Maximum number of samples (with balanced sampling for images)
            sampling_strategy: 'equal', 'random', or 'first'
            image_size: Target image size (default: 256 for SiT)
            transform: Custom transform (if None, uses default SiT transform)
        """
        self.data_source = Path(data_source)
        self.dataset_type = self._detect_dataset_type(dataset_type)
        self.train = train
        self.max_samples = max_samples
        self.sampling_strategy = sampling_strategy
        self.image_size = image_size
        
        # Default transform for SiT (3-channel RGB, [-1, 1] normalization)
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
        
        # Load data based on type
        if self.dataset_type == 'images':
            self._load_image_files()
        else:
            self._load_torchvision_dataset()
    
    def _detect_dataset_type(self, dataset_type: str) -> str:
        """Auto-detect dataset type if 'auto'"""
        if dataset_type != 'auto':
            return dataset_type
        
        # Check if it's a directory with images
        if self.data_source.is_dir():
            # Check for common image extensions
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPEG', '*.JPG', '*.PNG']:
                image_files.extend(list(self.data_source.rglob(ext)))
            
            if len(image_files) > 0:
                print(f"[INFO] Auto-detected dataset type: images ({len(image_files)} files)")
                return 'images'
        
        # Check for torchvision dataset markers
        data_source_name = self.data_source.name.lower()
        if 'cifar-10' in data_source_name or 'cifar10' in data_source_name:
            print(f"[INFO] Auto-detected dataset type: cifar10")
            return 'cifar10'
        elif 'cifar-100' in data_source_name or 'cifar100' in data_source_name:
            print(f"[INFO] Auto-detected dataset type: cifar100")
            return 'cifar100'
        elif 'svhn' in data_source_name:
            print(f"[INFO] Auto-detected dataset type: svhn")
            return 'svhn'
        elif 'dtd' in data_source_name or 'texture' in data_source_name:
            print(f"[INFO] Auto-detected dataset type: dtd")
            return 'dtd'
        
        # Default to images
        print(f"[INFO] Could not auto-detect, defaulting to: images")
        return 'images'
    
    def _load_image_files(self):
        """Load image files from directory"""
        from sit_diffpath_v2.utils.balanced_sampling import (
            smart_sampling, get_class_distribution_summary
        )
        
        # Collect image paths
        self.image_paths = []
        if self.data_source.is_dir():
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPEG', '*.JPG', '*.PNG']:
                self.image_paths.extend(list(self.data_source.rglob(ext)))
        
        print(f"[INFO] Found {len(self.image_paths)} images in {self.data_source}")
        
        # Analyze class distribution before sampling
        if len(self.image_paths) > 0:
            original_summary = get_class_distribution_summary(self.image_paths)
            print(f"[INFO] Original distribution: {original_summary}")
        
        # Apply smart sampling (클래스별 균등 샘플링)
        if self.max_samples and len(self.image_paths) > self.max_samples:
            print(f"[INFO] Applying smart sampling: {len(self.image_paths)} → {self.max_samples}")
            print(f"[INFO] Sampling strategy: {self.sampling_strategy}")
            
            self.image_paths = smart_sampling(
                image_paths=self.image_paths,
                max_samples=self.max_samples,
                sampling_strategy=self.sampling_strategy,
                random_seed=42
            )
            
            # Analyze distribution after sampling
            if len(self.image_paths) > 0:
                sampled_summary = get_class_distribution_summary(self.image_paths)
                print(f"[INFO] Sampled distribution: {sampled_summary}")
        
        print(f"[INFO] Using {len(self.image_paths)} images after sampling")
        
        # Image mode
        self.mode = 'images'
        self.data = None
    
    def _load_torchvision_dataset(self):
        """Load torchvision dataset"""
        print(f"[INFO] Loading torchvision dataset: {self.dataset_type}")
        
        # Simple transform for torchvision datasets (resize + normalize)
        torchvision_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
        # Load appropriate dataset
        if self.dataset_type == 'cifar10':
            self.data = datasets.CIFAR10(
                root=str(self.data_source),
                train=self.train,
                download=True,
                transform=torchvision_transform
            )
        elif self.dataset_type == 'cifar100':
            self.data = datasets.CIFAR100(
                root=str(self.data_source),
                train=self.train,
                download=True,
                transform=torchvision_transform
            )
        elif self.dataset_type == 'svhn':
            split = 'train' if self.train else 'test'
            self.data = datasets.SVHN(
                root=str(self.data_source),
                split=split,
                download=True,
                transform=torchvision_transform
            )
        elif self.dataset_type == 'dtd':
            split = 'train' if self.train else 'test'
            self.data = datasets.DTD(
                root=str(self.data_source),
                split=split,
                download=True,
                transform=torchvision_transform
            )
        else:
            raise ValueError(f"Unsupported dataset type: {self.dataset_type}")
        
        print(f"[INFO] Loaded {len(self.data)} samples from {self.dataset_type}")
        
        # Apply max_samples if specified (random sampling for torchvision datasets)
        if self.max_samples and len(self.data) > self.max_samples:
            print(f"[INFO] Sampling {self.max_samples} from {len(self.data)} samples")
            
            if self.sampling_strategy == 'random':
                indices = torch.randperm(len(self.data))[:self.max_samples].tolist()
            elif self.sampling_strategy == 'first':
                indices = list(range(self.max_samples))
            else:  # 'equal' - try to balance classes
                indices = self._balanced_indices_torchvision(self.max_samples)
            
            self.data = torch.utils.data.Subset(self.data, indices)
            print(f"[INFO] Using {len(self.data)} samples after sampling")
        
        # Torchvision mode
        self.mode = 'torchvision'
        self.image_paths = []
    
    def _balanced_indices_torchvision(self, max_samples: int) -> List[int]:
        """Get balanced indices for torchvision datasets with class labels"""
        try:
            # Get all labels
            if hasattr(self.data, 'targets'):
                labels = np.array(self.data.targets)
            elif hasattr(self.data, 'labels'):
                labels = np.array(self.data.labels)
            else:
                # Fallback to random sampling
                print("[WARNING] Cannot find labels for balanced sampling, using random")
                return torch.randperm(len(self.data))[:max_samples].tolist()
            
            # Get unique classes
            unique_classes = np.unique(labels)
            samples_per_class = max_samples // len(unique_classes)
            
            print(f"[INFO] Balanced sampling: {len(unique_classes)} classes, {samples_per_class} samples per class")
            
            # Sample from each class
            selected_indices = []
            for cls in unique_classes:
                cls_indices = np.where(labels == cls)[0]
                
                if len(cls_indices) >= samples_per_class:
                    # Random sample
                    selected = np.random.choice(cls_indices, samples_per_class, replace=False)
                else:
                    # Use all if not enough samples
                    selected = cls_indices
                
                selected_indices.extend(selected.tolist())
            
            # Shuffle
            np.random.shuffle(selected_indices)
            
            return selected_indices[:max_samples]
            
        except Exception as e:
            print(f"[WARNING] Balanced sampling failed: {e}, using random")
            return torch.randperm(len(self.data))[:max_samples].tolist()
    
    def __len__(self):
        if self.mode == 'images':
            return len(self.image_paths)
        else:
            return len(self.data)
    
    def __getitem__(self, idx):
        if self.mode == 'images':
            # Load image from file
            img_path = self.image_paths[idx]
            try:
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image
            except Exception as e:
                print(f"[WARNING] Failed to load {img_path}: {e}")
                # Return a dummy image (3-channel RGB)
                return torch.zeros(3, self.image_size, self.image_size)
        else:
            # Load from torchvision dataset
            data = self.data[idx]
            if isinstance(data, tuple):
                # (image, label) format
                return data[0]
            else:
                # Just image
                return data


def create_dataloader(
    data_source: Union[str, Path],
    dataset_type: str = 'auto',
    train: bool = True,
    batch_size: int = 4,
    max_samples: Optional[int] = None,
    sampling_strategy: str = 'equal',
    image_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Convenience function to create a DataLoader
    
    Args:
        data_source: Directory path or dataset root
        dataset_type: 'auto', 'images', 'cifar10', 'cifar100', 'svhn', 'dtd'
        train: Whether to use train split (for torchvision datasets)
        batch_size: Batch size
        max_samples: Maximum number of samples
        sampling_strategy: 'equal', 'random', or 'first'
        image_size: Target image size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers
    
    Returns:
        DataLoader
    """
    dataset = UnifiedDataset(
        data_source=data_source,
        dataset_type=dataset_type,
        train=train,
        max_samples=max_samples,
        sampling_strategy=sampling_strategy,
        image_size=image_size
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False
    )

