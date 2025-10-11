"""
Complete pipeline for SIT-based OOD detection with real dataset support
Supports ImageNet (ID) and various OOD datasets
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import json
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional

# Import the main OOD detector
from sit_ood_detector import InterpolantPathSignature


class OODEvaluator:
    """
    Comprehensive evaluation of OOD detection performance
    """
    
    def __init__(
        self,
        detector: InterpolantPathSignature,
        device: str = 'cuda'
    ):
        self.detector = detector
        self.device = torch.device(device)
        self.results = {}
        
    def evaluate_dataset(
        self,
        dataloader: DataLoader,
        dataset_name: str,
        is_ood: bool = False
    ) -> Dict:
        """
        Evaluate OOD detection on a dataset
        """
        print(f"\nEvaluating {dataset_name} (OOD: {is_ood})...")
        
        all_scores = []
        all_predictions = []
        
        self.detector.model.eval()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader)):
                if isinstance(batch, tuple):
                    images, _ = batch
                else:
                    images = batch
                
                images = images.to(self.device)
                
                # Process each image in batch
                for i in range(images.shape[0]):
                    img = images[i:i+1]
                    
                    # Get OOD detection result
                    predicted_ood, scores = self.detector.detect_ood(
                        img, 
                        return_scores=True
                    )
                    
                    all_scores.append(scores['ood_score'])
                    all_predictions.append(predicted_ood)
        
        # Convert to numpy arrays
        all_scores = np.array(all_scores)
        all_predictions = np.array(all_predictions)
        
        # Store results
        results = {
            'dataset': dataset_name,
            'is_ood': is_ood,
            'scores': all_scores,
            'predictions': all_predictions,
            'stats': {
                'mean': np.mean(all_scores),
                'std': np.std(all_scores),
                'min': np.min(all_scores),
                'max': np.max(all_scores),
                'median': np.median(all_scores)
            }
        }
        
        self.results[dataset_name] = results
        
        print(f"Dataset: {dataset_name}")
        print(f"  Mean score: {results['stats']['mean']:.4f}")
        print(f"  Std score: {results['stats']['std']:.4f}")
        print(f"  Min/Max: {results['stats']['min']:.4f} / {results['stats']['max']:.4f}")
        
        return results
    
    def compute_metrics(
        self,
        id_dataset: str = 'imagenet',
        ood_datasets: List[str] = ['svhn', 'cifar10']
    ) -> Dict:
        """
        Compute OOD detection metrics (AUROC, FPR95, etc.)
        """
        metrics = {}
        
        # Get ID scores
        id_scores = self.results[id_dataset]['scores']
        id_labels = np.zeros(len(id_scores))  # 0 for ID
        
        for ood_dataset in ood_datasets:
            if ood_dataset not in self.results:
                print(f"Warning: {ood_dataset} not found in results")
                continue
                
            # Get OOD scores
            ood_scores = self.results[ood_dataset]['scores']
            ood_labels = np.ones(len(ood_scores))  # 1 for OOD
            
            # Combine scores and labels
            all_scores = np.concatenate([id_scores, ood_scores])
            all_labels = np.concatenate([id_labels, ood_labels])
            
            # Compute AUROC
            auroc = roc_auc_score(all_labels, all_scores)
            
            # Compute FPR at 95% TPR
            fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
            idx_95 = np.argmin(np.abs(tpr - 0.95))
            fpr95 = fpr[idx_95]
            
            # Detection accuracy
            threshold = thresholds[idx_95]
            predictions = (all_scores > threshold).astype(int)
            accuracy = np.mean(predictions == all_labels)
            
            metrics[ood_dataset] = {
                'auroc': auroc,
                'fpr95': fpr95,
                'accuracy': accuracy,
                'threshold': threshold
            }
            
            print(f"\nMetrics for {id_dataset} vs {ood_dataset}:")
            print(f"  AUROC: {auroc:.4f}")
            print(f"  FPR@95TPR: {fpr95:.4f}")
            print(f"  Accuracy: {accuracy:.4f}")
        
        return metrics
    
    def plot_score_distributions(
        self,
        id_dataset: str = 'imagenet',
        ood_datasets: List[str] = ['svhn', 'cifar10'],
        save_path: Optional[str] = None
    ):
        """
        Plot score distributions for ID and OOD datasets
        """
        fig, axes = plt.subplots(1, len(ood_datasets), figsize=(6*len(ood_datasets), 5))
        
        if len(ood_datasets) == 1:
            axes = [axes]
        
        id_scores = self.results[id_dataset]['scores']
        
        for idx, ood_dataset in enumerate(ood_datasets):
            if ood_dataset not in self.results:
                continue
                
            ood_scores = self.results[ood_dataset]['scores']
            
            # Plot distributions
            axes[idx].hist(id_scores, bins=50, alpha=0.5, label=f'ID ({id_dataset})', 
                          density=True, color='blue')
            axes[idx].hist(ood_scores, bins=50, alpha=0.5, label=f'OOD ({ood_dataset})', 
                          density=True, color='red')
            
            axes[idx].set_xlabel('OOD Score')
            axes[idx].set_ylabel('Density')
            axes[idx].set_title(f'{id_dataset} vs {ood_dataset}')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Score distribution plot saved to {save_path}")
        else:
            plt.show()
    
    def plot_roc_curves(
        self,
        id_dataset: str = 'imagenet',
        ood_datasets: List[str] = ['svhn', 'cifar10'],
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curves for different OOD datasets
        """
        plt.figure(figsize=(8, 6))
        
        id_scores = self.results[id_dataset]['scores']
        
        for ood_dataset in ood_datasets:
            if ood_dataset not in self.results:
                continue
                
            ood_scores = self.results[ood_dataset]['scores']
            
            # Prepare labels
            id_labels = np.zeros(len(id_scores))
            ood_labels = np.ones(len(ood_scores))
            
            all_scores = np.concatenate([id_scores, ood_scores])
            all_labels = np.concatenate([id_labels, ood_labels])
            
            # Compute ROC curve
            fpr, tpr, _ = roc_curve(all_labels, all_scores)
            auroc = roc_auc_score(all_labels, all_scores)
            
            # Plot
            plt.plot(fpr, tpr, label=f'{ood_dataset} (AUROC={auroc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curves: {id_dataset} as ID')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"ROC curves saved to {save_path}")
        else:
            plt.show()
    
    def save_results(self, save_path: str):
        """
        Save evaluation results to JSON
        """
        # Convert numpy arrays to lists for JSON serialization
        results_to_save = {}
        
        for dataset, result in self.results.items():
            results_to_save[dataset] = {
                'dataset': result['dataset'],
                'is_ood': result['is_ood'],
                'stats': result['stats'],
                'num_samples': len(result['scores'])
            }
        
        with open(save_path, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        print(f"Results saved to {save_path}")


class NearOODGenerator:
    """
    Generate Near-OOD samples for testing
    """
    
    def __init__(self, base_dataset: torch.utils.data.Dataset):
        self.base_dataset = base_dataset
    
    def generate_near_ood(
        self,
        method: str = 'gaussian_noise',
        **kwargs
    ) -> torch.Tensor:
        """
        Generate Near-OOD samples using various methods
        """
        # Get a batch of ID samples
        indices = np.random.choice(len(self.base_dataset), 32)
        batch = torch.stack([self.base_dataset[i][0] for i in indices])
        
        if method == 'gaussian_noise':
            # Add small Gaussian noise
            noise_level = kwargs.get('noise_level', 0.1)
            noise = torch.randn_like(batch) * noise_level
            near_ood = batch + noise
            
        elif method == 'contrast_shift':
            # Slightly adjust contrast
            factor = kwargs.get('factor', 1.2)
            mean = batch.mean(dim=[2, 3], keepdim=True)
            near_ood = (batch - mean) * factor + mean
            
        elif method == 'rotation':
            # Small rotation
            angle = kwargs.get('angle', 5)
            near_ood = transforms.functional.rotate(batch, angle)
            
        elif method == 'mixup':
            # Mix with another sample
            alpha = kwargs.get('alpha', 0.2)
            indices2 = np.random.choice(len(self.base_dataset), 32)
            batch2 = torch.stack([self.base_dataset[i][0] for i in indices2])
            near_ood = (1 - alpha) * batch + alpha * batch2
            
        else:
            raise ValueError(f"Unknown Near-OOD generation method: {method}")
        
        return near_ood


def main():
    """
    Main evaluation pipeline
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='SiT-XL/2',
                       help='SIT model variant')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Image size')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for evaluation')
    parser.add_argument('--data-root', type=str, default='./data',
                       help='Root directory for datasets')
    parser.add_argument('--id-dataset', type=str, default='imagenet',
                       help='In-distribution dataset')
    parser.add_argument('--ood-datasets', type=str, nargs='+',
                       default=['svhn', 'cifar10', 'cifar100'],
                       help='OOD datasets to evaluate')
    parser.add_argument('--subset-size', type=int, default=1000,
                       help='Subset size for evaluation (None for full dataset)')
    parser.add_argument('--calibration-size', type=int, default=500,
                       help='Number of ID samples for calibration')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Output directory for results')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize components
    print("Initializing SIT OOD detector...")
    detector = InterpolantPathSignature(
        model_name=args.model,
        image_size=args.image_size,
        device=args.device
    )
    
    print("Setting up datasets...")
    dataset_manager = OODDatasetManager(
        image_size=args.image_size,
        data_root=args.data_root,
        batch_size=args.batch_size
    )
    
    # Load ID dataset for calibration
    print(f"\nLoading ID dataset ({args.id_dataset}) for calibration...")
    id_cal_loader = dataset_manager.get_imagenet_loader(
        split='val',
        subset_size=args.calibration_size
    )
    
    # Calibrate thresholds
    print("\nCalibrating OOD detector...")
    detector.calibrate_thresholds(id_cal_loader, percentile=95.0)
    
    # Initialize evaluator
    evaluator = OODEvaluator(detector, device=args.device)
    
    # Evaluate ID dataset
    print(f"\nEvaluating ID dataset ({args.id_dataset})...")
    id_eval_loader = dataset_manager.get_imagenet_loader(
        split='val',
        subset_size=args.subset_size
    )
    evaluator.evaluate_dataset(id_eval_loader, args.id_dataset, is_ood=False)
    
    # Evaluate OOD datasets
    for ood_dataset in args.ood_datasets:
        try:
            print(f"\nEvaluating OOD dataset ({ood_dataset})...")
            ood_loader = dataset_manager.get_ood_loader(
                ood_dataset,
                subset_size=args.subset_size
            )
            evaluator.evaluate_dataset(ood_loader, ood_dataset, is_ood=True)
        except Exception as e:
            print(f"Error evaluating {ood_dataset}: {e}")
            continue
    
    # Compute metrics
    print("\n" + "="*50)
    print("Computing OOD detection metrics...")
    metrics = evaluator.compute_metrics(
        id_dataset=args.id_dataset,
        ood_datasets=args.ood_datasets
    )
    
    # Save metrics to JSON
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Score distributions
    evaluator.plot_score_distributions(
        id_dataset=args.id_dataset,
        ood_datasets=args.ood_datasets,
        save_path=output_dir / 'score_distributions.png'
    )
    
    # ROC curves
    evaluator.plot_roc_curves(
        id_dataset=args.id_dataset,
        ood_datasets=args.ood_datasets,
        save_path=output_dir / 'roc_curves.png'
    )
    
    # Save detailed results
    evaluator.save_results(output_dir / 'detailed_results.json')
    
    print("\n" + "="*50)
    print("Evaluation complete!")
    print(f"Results saved to {output_dir}")
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY OF RESULTS")
    print("="*50)
    
    for ood_dataset, metric in metrics.items():
        print(f"\n{args.id_dataset} vs {ood_dataset}:")
        print(f"  AUROC: {metric['auroc']:.4f}")
        print(f"  FPR@95TPR: {metric['fpr95']:.4f}")
        print(f"  Detection Accuracy: {metric['accuracy']:.4f}")


if __name__ == "__main__":
    main()


class OODDatasetManager:
    """
    Manage ID and OOD datasets for evaluation
    """
    
    def __init__(
        self,
        image_size: int = 256,
        data_root: str = './data',
        batch_size: int = 32,
        num_workers: int = 4
    ):
        self.image_size = image_size
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def get_imagenet_loader(
        self, 
        split: str = 'val',
        subset_size: Optional[int] = None
    ) -> DataLoader:
        """
        Get ImageNet dataloader (ID dataset)
        """
        dataset = torchvision.datasets.ImageNet(
            root=self.data_root / 'imagenet',
            split=split,
            transform=self.transform
        )
        
        if subset_size:
            indices = np.random.choice(len(dataset), subset_size, replace=False)
            dataset = torch.utils.data.Subset(dataset, indices)
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def get_ood_loader(
        self, 
        dataset_name: str,
        subset_size: Optional[int] = None
    ) -> DataLoader:
        """
        Get OOD dataset loader
        
        Supported datasets:
        - 'svhn': SVHN (Street View House Numbers)
        - 'cifar10': CIFAR-10
        - 'cifar100': CIFAR-100
        - 'places365': Places365
        - 'texture': Describable Textures Dataset
        - 'lsun': LSUN
        """
        
        if dataset_name == 'svhn':
            dataset = torchvision.datasets.SVHN(
                root=self.data_root / 'svhn',
                split='test',
                transform=self.transform,
                download=True
            )
        elif dataset_name == 'cifar10':
            dataset = torchvision.datasets.CIFAR10(
                root=self.data_root / 'cifar10',
                train=False,
                transform=self.transform,
                download=True
            )
        elif dataset_name == 'cifar100':
            dataset = torchvision.datasets.CIFAR100(
                root=self.data_root / 'cifar100',
                train=False,
                transform=self.transform,
                download=True
            )
        elif dataset_name == 'places365':
            # Places365 requires manual download
            dataset = torchvision.datasets.Places365(
                root=self.data_root / 'places365',
                split='val',
                small=True,
                transform=self.transform
            )
        elif dataset_name == 'texture':
            dataset = torchvision.datasets.DTD(
                root=self.data_root / 'dtd',
                split='test',
                transform=self.transform,
                download=True
            )
        elif dataset_name == 'lsun':
            dataset = torchvision.datasets.LSUN(
                root=self.data_root / 'lsun',
                classes='test',
                transform=self.transform
            )
        else:
            raise ValueError(f"Unknown OOD dataset: {dataset_name}")
        
        if subset_size:
            indices = np.random.choice(len(dataset), subset_size, replace=False)
            dataset = torch.utils.data.Subset(dataset, indices)
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )