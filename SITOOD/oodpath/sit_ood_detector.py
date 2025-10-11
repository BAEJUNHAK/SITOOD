"""
SIT-based Near-OOD Detection using Interpolant Path Signature
This implementation uses pretrained SIT models from https://github.com/willisma/SiT
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
from scipy import stats

# Import SIT model components
import sys
sys.path.append('./SiT')  # Assuming SiT repo is cloned in current directory

from models import SiT_models
from diffusion import create_diffusion
from download import find_model

class InterpolantPathSignature:
    """
    Compute path signatures for interpolant trajectories in SIT
    to detect Near-OOD samples
    """
    
    def __init__(
        self, 
        model_name: str = "SiT-XL/2",
        image_size: int = 256,
        num_classes: int = 1000,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize with pretrained SIT model
        
        Args:
            model_name: SIT model variant (e.g., "SiT-XL/2", "SiT-L/4")
            image_size: Input image size
            num_classes: Number of ImageNet classes
            device: Computing device
        """
        self.device = torch.device(device)
        self.image_size = image_size
        self.num_classes = num_classes
        
        # Load pretrained SIT model
        self.model = self._load_sit_model(model_name)
        self.model.eval()
        
        # Create diffusion/interpolant object
        self.diffusion = create_diffusion(
            timestep_respacing="",  # Use default 1000 steps
            noise_schedule="linear",  # Can be 'linear', 'cosine', etc.
        )
        
        # Path signature parameters
        self.num_time_steps = 100  # Number of points along interpolant path
        self.signature_degree = 4   # Maximum degree of path signature
        
        # OOD detection thresholds (to be calibrated)
        self.thresholds = {
            'signature_deviation': None,
            'coherence': None,
            'bidirectional': None
        }
        
        # Store ID statistics for calibration
        self.id_statistics = None
        
    def _load_sit_model(self, model_name: str) -> nn.Module:
        """
        Load pretrained SIT model from checkpoint
        """
        # Create model
        model = SiT_models[model_name](
            input_size=self.image_size // 8,  # Assuming VAE with 8x downsampling
            num_classes=self.num_classes,
            learn_sigma=True,  # SIT can predict variance
        ).to(self.device)
        
        # Download and load checkpoint
        ckpt_path = find_model(model_name)
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if "ema" in checkpoint:  # Use EMA weights if available
            checkpoint = checkpoint["ema"]
        elif "model" in checkpoint:
            checkpoint = checkpoint["model"]
            
        model.load_state_dict(checkpoint)
        
        print(f"Loaded SIT model: {model_name} from {ckpt_path}")
        return model
    
    def interpolate_at_t(
        self, 
        x: torch.Tensor, 
        t: float,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Interpolate between data and noise at time t
        Using linear interpolant: x_t = (1-t) * x + t * z
        """
        if noise is None:
            noise = torch.randn_like(x)
        
        # Linear interpolation (can be changed to other interpolants)
        x_t = (1 - t) * x + t * noise
        return x_t
    
    def predict_velocity(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor,
        y: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict velocity field at time t using SIT model
        
        Args:
            x_t: Interpolated sample at time t
            t: Time step (scaled to model's expected range)
            y: Optional class label for conditional generation
        """
        # Convert t to model's expected format (usually 0-999 discrete steps)
        t_discrete = (t * 999).long()
        
        with torch.no_grad():
            # Model prediction (could be noise, velocity, or score)
            model_output = self.model(x_t, t_discrete, y)
            
            # For SIT, we typically predict velocity
            # If model predicts noise, convert to velocity
            if self.model.prediction_type == "epsilon":
                # Convert noise to velocity: v = (x - z) / (1 - 2t)
                noise = model_output[:, :3]  # First 3 channels are noise
                velocity = self._noise_to_velocity(x_t, noise, t)
            elif self.model.prediction_type == "v":
                velocity = model_output[:, :3]
            else:
                velocity = model_output[:, :3]
                
        return velocity
    
    def _noise_to_velocity(
        self, 
        x_t: torch.Tensor, 
        noise: torch.Tensor, 
        t: float
    ) -> torch.Tensor:
        """
        Convert noise prediction to velocity prediction
        """
        # For linear interpolant: v = (z - x) = (x_t - (1-t)x) / t - x_t / (1-t)
        # Simplified: v = noise - x_t
        velocity = noise - x_t
        return velocity
    
    def compute_interpolant_path(
        self, 
        x: torch.Tensor,
        return_velocities: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute full interpolant path from data to noise
        
        Args:
            x: Input data sample
            return_velocities: Whether to return velocity predictions
            
        Returns:
            path: Tensor of shape (num_time_steps, *x.shape)
            velocities: Tensor of velocities along path
        """
        path = []
        velocities = []
        noise = torch.randn_like(x)
        
        time_steps = torch.linspace(0, 1, self.num_time_steps).to(self.device)
        
        for t in time_steps:
            # Interpolate at time t
            x_t = self.interpolate_at_t(x, t, noise)
            path.append(x_t)
            
            if return_velocities:
                # Predict velocity at this point
                t_tensor = torch.tensor([t]).to(self.device)
                v_t = self.predict_velocity(x_t, t_tensor)
                velocities.append(v_t)
        
        path = torch.stack(path)
        velocities = torch.stack(velocities) if return_velocities else None
        
        return path, velocities
    
    def compute_path_signature(
        self, 
        path: torch.Tensor,
        velocities: Optional[torch.Tensor] = None
    ) -> Dict[int, torch.Tensor]:
        """
        Compute path signature up to specified degree
        Using Chen's iterated integrals
        
        Args:
            path: Interpolant path of shape (T, C, H, W)
            velocities: Velocity field along path
            
        Returns:
            Dictionary mapping signature degree to tensor
        """
        signature = {}
        
        # Flatten spatial dimensions for signature computation
        path_flat = path.view(path.shape[0], -1)
        
        # Degree 0: Initial point
        signature[0] = path_flat[0]
        
        # Degree 1: Displacement
        signature[1] = path_flat[-1] - path_flat[0]
        
        # Degree 2: Signed area (using Lévy area formula)
        signature[2] = self._compute_signed_area(path_flat)
        
        if velocities is not None:
            velocities_flat = velocities.view(velocities.shape[0], -1)
            
            # Degree 3: Signed volume with velocity coupling
            signature[3] = self._compute_signed_volume(path_flat, velocities_flat)
            
            # Degree 4: Higher-order coupling
            signature[4] = self._compute_hypervolume(path_flat, velocities_flat)
        
        return signature
    
    def _compute_signed_area(self, path: torch.Tensor) -> torch.Tensor:
        """
        Compute second-order signature (signed area)
        """
        T, D = path.shape
        area = torch.zeros(D, D).to(self.device)
        
        for i in range(T - 1):
            dp = path[i + 1] - path[i]
            # Anti-symmetric part gives signed area
            area += torch.outer(path[i], dp) - torch.outer(dp, path[i])
        
        # Return flattened upper triangular part
        return area[torch.triu_indices(D, D, offset=1)]
    
    def _compute_signed_volume(
        self, 
        path: torch.Tensor, 
        velocities: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute third-order signature with velocity coupling
        """
        T, D = path.shape
        
        # Simplified: compute path-velocity correlation
        volume = torch.zeros(min(D, 100)).to(self.device)  # Limit dimension for efficiency
        
        for i in range(T - 1):
            dp = path[i + 1] - path[i]
            dv = velocities[i + 1] - velocities[i]
            
            # Triple product for volume
            volume[:min(D, 100)] += (dp[:min(D, 100)] * dv[:min(D, 100)] * path[i, :min(D, 100)])
        
        return volume
    
    def _compute_hypervolume(
        self, 
        path: torch.Tensor, 
        velocities: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute fourth-order signature
        """
        T, D = path.shape
        
        # Very simplified: compute statistical moments
        path_moments = torch.tensor([
            path.mean(),
            path.std(),
            stats.skew(path.cpu().numpy().flatten()),
            stats.kurtosis(path.cpu().numpy().flatten())
        ]).to(self.device)
        
        velocity_moments = torch.tensor([
            velocities.mean(),
            velocities.std(),
            stats.skew(velocities.cpu().numpy().flatten()),
            stats.kurtosis(velocities.cpu().numpy().flatten())
        ]).to(self.device)
        
        return torch.cat([path_moments, velocity_moments])
    
    def compute_signature_coherence(
        self, 
        signature: Dict[int, torch.Tensor]
    ) -> float:
        """
        Measure coherence between signature components
        ID samples should have high coherence
        """
        coherence_scores = []
        
        for i in range(len(signature) - 1):
            sig_i = signature[i].flatten()
            sig_j = signature[i + 1].flatten()
            
            # Use cosine similarity for coherence
            if len(sig_i) > 0 and len(sig_j) > 0:
                # Truncate to same length
                min_len = min(len(sig_i), len(sig_j))
                sig_i = sig_i[:min_len]
                sig_j = sig_j[:min_len]
                
                cos_sim = torch.nn.functional.cosine_similarity(
                    sig_i.unsqueeze(0), 
                    sig_j.unsqueeze(0)
                )
                coherence_scores.append(cos_sim.item())
        
        return np.mean(coherence_scores) if coherence_scores else 0.0
    
    def compute_bidirectional_consistency(
        self, 
        x: torch.Tensor
    ) -> Dict[str, float]:
        """
        Check consistency between forward and backward interpolation
        """
        # Forward path: x → noise
        forward_path, forward_velocities = self.compute_interpolant_path(x)
        
        # Get final noise
        z = forward_path[-1]
        
        # Backward path: noise → x
        # Note: This is simplified; full implementation would reverse the SDE
        backward_path, backward_velocities = self.compute_interpolant_path(z)
        
        # Compute reconstruction error
        x_recon = backward_path[-1]
        reconstruction_error = torch.norm(x - x_recon).item()
        
        # Compute path asymmetry
        path_difference = torch.norm(forward_path - torch.flip(backward_path, [0])).item()
        
        # Compute velocity field asymmetry
        velocity_asymmetry = torch.norm(
            forward_velocities + torch.flip(backward_velocities, [0])
        ).item()
        
        return {
            'reconstruction_error': reconstruction_error,
            'path_asymmetry': path_difference,
            'velocity_asymmetry': velocity_asymmetry
        }
    
    def multi_scale_temporal_analysis(
        self, 
        x: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Analyze interpolant path at multiple temporal resolutions
        """
        resolutions = [10, 25, 50, 100, 200]
        smoothness_scores = []
        
        noise = torch.randn_like(x)
        
        for num_steps in resolutions:
            time_steps = torch.linspace(0, 1, num_steps).to(self.device)
            velocities = []
            
            for t in time_steps:
                x_t = self.interpolate_at_t(x, t, noise)
                t_tensor = torch.tensor([t]).to(self.device)
                v_t = self.predict_velocity(x_t, t_tensor)
                velocities.append(v_t.flatten())
            
            velocities = torch.stack(velocities)
            
            # Compute smoothness as inverse of total variation
            tv = torch.sum(torch.abs(velocities[1:] - velocities[:-1]))
            smoothness = 1.0 / (1.0 + tv.item())
            smoothness_scores.append(smoothness)
        
        # Compute scale consistency
        scale_consistency = np.std(smoothness_scores)
        
        return {
            'smoothness_scores': np.array(smoothness_scores),
            'scale_consistency': scale_consistency,
            'resolutions': resolutions
        }
    
    def detect_ood(
        self, 
        x: torch.Tensor,
        return_scores: bool = False
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Main OOD detection function
        
        Args:
            x: Input sample (C, H, W)
            return_scores: Whether to return detailed scores
            
        Returns:
            is_ood: Boolean indicating OOD detection
            scores: Dictionary of detailed scores (if requested)
        """
        # Add batch dimension if needed
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        
        x = x.to(self.device)
        
        # 1. Compute interpolant path and signature
        path, velocities = self.compute_interpolant_path(x)
        signature = self.compute_path_signature(path, velocities)
        
        # 2. Compute signature-based metrics
        coherence = self.compute_signature_coherence(signature)
        
        # Compute signature norm pattern
        norms = [torch.norm(signature[i]).item() for i in range(len(signature))]
        norm_pattern = np.array(norms)
        
        # Expected decay for ID samples (exponential decay)
        expected_decay = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])[:len(norms)]
        expected_pattern = expected_decay * norms[0] if norms[0] > 0 else expected_decay
        
        # Pattern deviation
        signature_deviation = np.linalg.norm(norm_pattern - expected_pattern)
        
        # 3. Bidirectional consistency check
        bidirectional_scores = self.compute_bidirectional_consistency(x)
        
        # 4. Multi-scale temporal analysis
        multiscale_scores = self.multi_scale_temporal_analysis(x)
        
        # 5. Combine scores for final decision
        ood_score = self._combine_scores(
            signature_deviation,
            coherence,
            bidirectional_scores,
            multiscale_scores
        )
        
        # Determine if OOD based on calibrated thresholds
        is_ood = self._check_ood(ood_score)
        
        if return_scores:
            scores = {
                'ood_score': ood_score,
                'signature_deviation': signature_deviation,
                'coherence': coherence,
                'bidirectional': bidirectional_scores,
                'multiscale': multiscale_scores,
                'signature_norms': norms
            }
            return is_ood, scores
        
        return is_ood, None
    
    def _combine_scores(
        self, 
        signature_deviation: float,
        coherence: float,
        bidirectional_scores: Dict,
        multiscale_scores: Dict
    ) -> float:
        """
        Combine multiple metrics into single OOD score
        Higher score indicates more likely OOD
        """
        # Normalize scores
        sig_score = signature_deviation / (coherence + 1e-6)
        
        bidirect_score = (
            0.3 * bidirectional_scores['reconstruction_error'] +
            0.3 * bidirectional_scores['path_asymmetry'] +
            0.4 * bidirectional_scores['velocity_asymmetry']
        )
        
        scale_score = multiscale_scores['scale_consistency']
        
        # Weighted combination
        ood_score = (
            0.4 * sig_score +
            0.3 * bidirect_score +
            0.3 * scale_score
        )
        
        return ood_score
    
    def _check_ood(self, ood_score: float) -> bool:
        """
        Check if sample is OOD based on calibrated threshold
        """
        if self.thresholds['signature_deviation'] is None:
            # Use default threshold if not calibrated
            return ood_score > 1.0
        
        return ood_score > self.thresholds['signature_deviation']
    
    def calibrate_thresholds(
        self, 
        id_data_loader: torch.utils.data.DataLoader,
        percentile: float = 95.0
    ):
        """
        Calibrate OOD detection thresholds using ID data
        
        Args:
            id_data_loader: DataLoader containing ID samples
            percentile: Percentile for threshold setting
        """
        print("Calibrating OOD detection thresholds...")
        
        all_scores = []
        
        with torch.no_grad():
            for batch in tqdm(id_data_loader):
                if isinstance(batch, tuple):
                    x, _ = batch
                else:
                    x = batch
                
                x = x.to(self.device)
                
                for i in range(x.shape[0]):
                    _, scores = self.detect_ood(x[i], return_scores=True)
                    all_scores.append(scores['ood_score'])
        
        all_scores = np.array(all_scores)
        
        # Set threshold at specified percentile
        threshold = np.percentile(all_scores, percentile)
        self.thresholds['signature_deviation'] = threshold
        
        # Store statistics for analysis
        self.id_statistics = {
            'mean': np.mean(all_scores),
            'std': np.std(all_scores),
            'min': np.min(all_scores),
            'max': np.max(all_scores),
            'percentiles': {
                p: np.percentile(all_scores, p) 
                for p in [25, 50, 75, 90, 95, 99]
            }
        }
        
        print(f"Threshold set at {percentile}th percentile: {threshold:.4f}")
        print(f"ID statistics: {self.id_statistics}")
    
    def visualize_path_signature(
        self, 
        x: torch.Tensor,
        save_path: Optional[str] = None
    ):
        """
        Visualize interpolant path and signature components
        """
        # Compute path and signature
        path, velocities = self.compute_interpolant_path(x)
        signature = self.compute_path_signature(path, velocities)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Plot path evolution (PCA projection)
        path_flat = path.view(path.shape[0], -1).cpu().numpy()
        
        # Simple 2D projection using first two principal components
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        path_2d = pca.fit_transform(path_flat)
        
        axes[0, 0].plot(path_2d[:, 0], path_2d[:, 1], 'b-', alpha=0.7)
        axes[0, 0].scatter(path_2d[0, 0], path_2d[0, 1], c='g', s=100, label='Start')
        axes[0, 0].scatter(path_2d[-1, 0], path_2d[-1, 1], c='r', s=100, label='End')
        axes[0, 0].set_title('Interpolant Path (PCA)')
        axes[0, 0].legend()
        
        # Plot velocity magnitudes
        velocity_norms = torch.norm(velocities.view(velocities.shape[0], -1), dim=1).cpu()
        axes[0, 1].plot(velocity_norms)
        axes[0, 1].set_title('Velocity Magnitude Along Path')
        axes[0, 1].set_xlabel('Time Step')
        
        # Plot signature norms
        sig_norms = [torch.norm(signature[i]).item() for i in range(len(signature))]
        axes[0, 2].bar(range(len(sig_norms)), sig_norms)
        axes[0, 2].set_title('Signature Component Norms')
        axes[0, 2].set_xlabel('Signature Degree')
        
        # Multi-scale analysis
        multiscale = self.multi_scale_temporal_analysis(x)
        axes[1, 0].plot(multiscale['resolutions'], multiscale['smoothness_scores'])
        axes[1, 0].set_title('Multi-Scale Smoothness')
        axes[1, 0].set_xlabel('Temporal Resolution')
        
        # Bidirectional consistency
        bidirect = self.compute_bidirectional_consistency(x)
        axes[1, 1].bar(range(len(bidirect)), list(bidirect.values()))
        axes[1, 1].set_xticks(range(len(bidirect)))
        axes[1, 1].set_xticklabels(list(bidirect.keys()), rotation=45)
        axes[1, 1].set_title('Bidirectional Consistency Metrics')
        
        # OOD score components
        _, scores = self.detect_ood(x, return_scores=True)
        score_names = ['Signature Dev', 'Coherence', 'Scale Consistency']
        score_values = [
            scores['signature_deviation'],
            scores['coherence'],
            scores['multiscale']['scale_consistency']
        ]
        axes[1, 2].bar(range(len(score_names)), score_values)
        axes[1, 2].set_xticks(range(len(score_names)))
        axes[1, 2].set_xticklabels(score_names, rotation=45)
        axes[1, 2].set_title(f'Score Components (OOD: {scores["ood_score"]:.3f})')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()


def main():
    """
    Example usage and testing
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='SiT-XL/2',
                       help='SIT model variant')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Image size')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Batch size for calibration')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    args = parser.parse_args()
    
    # Initialize detector
    detector = InterpolantPathSignature(
        model_name=args.model,
        image_size=args.image_size,
        device=args.device
    )
    
    # Example: Create synthetic data for testing
    print("Testing with synthetic data...")
    
    # ID sample (random noise for testing)
    id_sample = torch.randn(3, args.image_size, args.image_size)
    
    # Near-OOD sample (slightly different distribution)
    ood_sample = torch.randn(3, args.image_size, args.image_size) * 1.5 + 0.5
    
    # Detect OOD
    print("\nTesting ID sample...")
    is_ood_id, scores_id = detector.detect_ood(id_sample, return_scores=True)
    print(f"ID sample detected as OOD: {is_ood_id}")
    print(f"OOD score: {scores_id['ood_score']:.4f}")
    
    print("\nTesting OOD sample...")
    is_ood_ood, scores_ood = detector.detect_ood(ood_sample, return_scores=True)
    print(f"OOD sample detected as OOD: {is_ood_ood}")
    print(f"OOD score: {scores_ood['ood_score']:.4f}")
    
    # Visualize
    print("\nGenerating visualizations...")
    detector.visualize_path_signature(id_sample, 'id_sample_analysis.png')
    detector.visualize_path_signature(ood_sample, 'ood_sample_analysis.png')
    
    print("\nVisualization saved to id_sample_analysis.png and ood_sample_analysis.png")


if __name__ == "__main__":
    main()