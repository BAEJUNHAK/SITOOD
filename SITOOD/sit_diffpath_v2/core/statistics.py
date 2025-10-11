"""
Enhanced Statistics for SiT-DiffPath v2
========================================

Phase 1: Basic DiffPath Statistics
- S^(1): Speed-based statistics (cumulative velocity)
- S^(2): Curvature-based statistics (velocity change rate)

Phase 2: SiT-Specific Geometric Statistics
- L: Actual path length in latent space
- η: Straightness (direct distance / path length ratio)
- κ̄: Normalized curvature (scale-invariant direction change)
- Hutchinson divergence estimation
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod


class StatisticsComputer(ABC):
    """Abstract base class for statistics computation"""

    @abstractmethod
    def compute(self, *args, **kwargs) -> Dict[str, np.ndarray]:
        """Compute statistics and return as dictionary"""
        pass


class BasicDiffPathStatistics(StatisticsComputer):
    """
    Phase 1: Basic DiffPath Statistics
    Traditional velocity-based statistics adapted for SiT
    """

    def __init__(self, normalize_by_steps: bool = True):
        """
        Args:
            normalize_by_steps: Whether to normalize by number of time steps
        """
        self.normalize_by_steps = normalize_by_steps

    def compute(self, velocities: List[torch.Tensor]) -> Dict[str, np.ndarray]:
        """
        Compute basic DiffPath statistics from velocity sequence

        Args:
            velocities: List[Tensor] - Time-ordered velocity predictions (T, B, C, H, W)

        Returns:
            Dict containing S^(1) and S^(2) statistics
        """
        if len(velocities) == 0:
            raise ValueError("Empty velocities list")

        # Convert to numpy array: (T, B, C, H, W)
        v_array = np.array([v.cpu().numpy() if isinstance(v, torch.Tensor) else v for v in velocities])
        
        # Debug: 실제 차원 확인
        print(f"[DEBUG] v_array shape: {v_array.shape}")
        print(f"[DEBUG] velocities length: {len(velocities)}")
        if len(velocities) > 0:
            print(f"[DEBUG] First velocity shape: {velocities[0].shape}")
        
        batch_size = v_array.shape[1] if len(v_array.shape) > 1 else 1
        n_steps = len(velocities)

        # === S^(1): Speed-based Statistics ===
        # Velocity magnitude at each time step - 차원에 따라 동적으로 처리
        if len(v_array.shape) == 5:  # (T, B, C, H, W)
            # 공간 차원을 flatten하여 계산: (T, B, C*H*W) -> (T, B)
            spatial_dims = tuple(range(2, len(v_array.shape)))  # (2, 3, 4) for 5D
            v_magnitudes = np.linalg.norm(v_array.reshape(v_array.shape[0], v_array.shape[1], -1), axis=2)  # (T, B)
        elif len(v_array.shape) == 4:  # (T, C, H, W) - batch_size=1인 경우
            v_magnitudes = np.linalg.norm(v_array.reshape(v_array.shape[0], -1), axis=1)  # (T,)
            v_magnitudes = v_magnitudes[:, np.newaxis]  # (T, 1)로 변환
        else:
            raise ValueError(f"Unexpected v_array shape: {v_array.shape}")

        print(f"[DEBUG] v_magnitudes shape: {v_magnitudes.shape}")

        # S^(1): Cumulative speed (approximates path length)
        S1_speed_sum = np.sum(v_magnitudes, axis=0)  # (B,)
        S1_speed_mean = np.mean(v_magnitudes, axis=0)  # (B,)
        S1_speed_std = np.std(v_magnitudes, axis=0)  # (B,)
        S1_speed_max = np.max(v_magnitudes, axis=0)  # (B,)

        # === S^(2): Curvature-based Statistics ===
        if n_steps > 1:
            # Velocity differences (acceleration proxy)
            v_diff = v_array[1:] - v_array[:-1]  # (T-1, B, C, H, W)
            # Fix: Reshape for proper norm calculation with 4 channels
            curvature_magnitudes = np.linalg.norm(v_diff.reshape(v_diff.shape[0], v_diff.shape[1], -1), axis=2)  # (T-1, B)

            # S^(2): Cumulative curvature
            S2_curv_sum = np.sum(curvature_magnitudes, axis=0)  # (B,)
            S2_curv_mean = np.mean(curvature_magnitudes, axis=0)  # (B,)
            S2_curv_std = np.std(curvature_magnitudes, axis=0)  # (B,)
            S2_curv_max = np.max(curvature_magnitudes, axis=0)  # (B,)
        else:
            # Single time point case
            S2_curv_sum = np.zeros(batch_size)
            S2_curv_mean = np.zeros(batch_size)
            S2_curv_std = np.zeros(batch_size)
            S2_curv_max = np.zeros(batch_size)

        # Normalization by number of steps (optional)
        if self.normalize_by_steps:
            S1_speed_sum = S1_speed_sum / max(1, n_steps)
            S2_curv_sum = S2_curv_sum / max(1, n_steps - 1)

        return {
            # S^(1): Speed statistics
            'S1_speed_sum': S1_speed_sum,
            'S1_speed_mean': S1_speed_mean,
            'S1_speed_std': S1_speed_std,
            'S1_speed_max': S1_speed_max,

            # S^(2): Curvature statistics
            'S2_curv_sum': S2_curv_sum,
            'S2_curv_mean': S2_curv_mean,
            'S2_curv_std': S2_curv_std,
            'S2_curv_max': S2_curv_max,

            # Raw trajectories for further analysis
            'velocity_magnitudes': v_magnitudes,  # (T, B)
            'curvature_magnitudes': curvature_magnitudes if n_steps > 1 else np.zeros((0, batch_size))
        }

    def get_core_features(self, stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract core 1D feature for KDE (as in original DiffPath)

        Args:
            stats_dict: Result from compute()

        Returns:
            Core feature vector (N, 1) - typically S^(2) sum
        """
        return stats_dict['S2_curv_sum'].reshape(-1, 1)

    def get_basic_features(self, stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract basic feature vector for GMM

        Args:
            stats_dict: Result from compute()

        Returns:
            Feature vector (N, 4) - [S1_sum, S1_std, S2_sum, S2_std]
        """
        return np.column_stack([
            stats_dict['S1_speed_sum'],
            stats_dict['S1_speed_std'],
            stats_dict['S2_curv_sum'],
            stats_dict['S2_curv_std']
        ])


class SiTGeometricStatistics(StatisticsComputer):
    """
    Phase 2: SiT-Specific Geometric Statistics
    Leverage SiT's linear interpolant properties for enhanced path analysis
    """

    def __init__(self, eps: float = 1e-10):
        """
        Args:
            eps: Small value for numerical stability
        """
        self.eps = eps

    def compute(self, z_path: List[torch.Tensor], v_path: List[torch.Tensor]) -> Dict[str, np.ndarray]:
        """
        Compute SiT-specific geometric statistics

        Args:
            z_path: List[Tensor] - Actual trajectory points (T, B, C, H, W)
            v_path: List[Tensor] - Velocity predictions (T, B, C, H, W)

        Returns:
            Dict containing L, η, κ̄ statistics
        """
        if len(z_path) == 0 or len(v_path) == 0:
            raise ValueError("Empty path lists")

        if len(z_path) != len(v_path):
            raise ValueError(f"Path length mismatch: z_path={len(z_path)}, v_path={len(v_path)}")

        # Convert to numpy and flatten spatial dimensions
        z_flat = np.array([z.cpu().numpy().reshape(z.shape[0], -1) if isinstance(z, torch.Tensor) else z.reshape(z.shape[0], -1)
                          for z in z_path])  # (T, B, D)
        v_flat = np.array([v.cpu().numpy().reshape(v.shape[0], -1) if isinstance(v, torch.Tensor) else v.reshape(v.shape[0], -1)
                          for v in v_path])  # (T, B, D)

        batch_size = z_flat.shape[1]
        n_steps = len(z_path)

        # === L: Actual Path Length ===
        if n_steps > 1:
            # Path segments between consecutive points
            path_segments = z_flat[1:] - z_flat[:-1]  # (T-1, B, D)
            segment_lengths = np.linalg.norm(path_segments, axis=2)  # (T-1, B)
            L_path_length = np.sum(segment_lengths, axis=0)  # (B,)
        else:
            L_path_length = np.zeros(batch_size)

        # === η: Straightness (Path Efficiency) ===
        # Direct distance from start to end
        direct_distance = np.linalg.norm(z_flat[-1] - z_flat[0], axis=1)  # (B,)

        # Straightness: η = direct_distance / path_length
        # η ∈ (0, 1] where 1 = perfectly straight
        eta_straightness = direct_distance / (L_path_length + self.eps)  # (B,)
        eta_straightness = np.clip(eta_straightness, 0, 1)  # Ensure [0,1] range

        # === κ̄: Normalized Curvature (Scale-Invariant) ===
        if n_steps > 2:
            # Compute curvature at each interior point
            curvatures = []
            for t in range(1, n_steps - 1):
                # Three consecutive points for curvature calculation
                p_prev = z_flat[t-1]  # (B, D)
                p_curr = z_flat[t]    # (B, D)
                p_next = z_flat[t+1]  # (B, D)

                # Vectors to adjacent points
                v1 = p_curr - p_prev  # (B, D)
                v2 = p_next - p_curr  # (B, D)

                # Curvature as change in direction (normalized by distance)
                v1_norm = np.linalg.norm(v1, axis=1, keepdims=True)  # (B, 1)
                v2_norm = np.linalg.norm(v2, axis=1, keepdims=True)  # (B, 1)

                # Unit vectors
                v1_unit = v1 / (v1_norm + self.eps)  # (B, D)
                v2_unit = v2 / (v2_norm + self.eps)  # (B, D)

                # Curvature as magnitude of direction change
                direction_change = v2_unit - v1_unit  # (B, D)
                curvature = np.linalg.norm(direction_change, axis=1)  # (B,)

                # Normalize by average segment length for scale invariance
                avg_segment_length = (v1_norm.squeeze() + v2_norm.squeeze()) / 2
                normalized_curvature = curvature / (avg_segment_length + self.eps)  # (B,)

                curvatures.append(normalized_curvature)

            # Aggregate curvatures
            curvature_array = np.array(curvatures)  # (T-2, B)
            kappa_normalized_mean = np.mean(curvature_array, axis=0)  # (B,)
            kappa_normalized_max = np.max(curvature_array, axis=0)   # (B,)
            kappa_normalized_std = np.std(curvature_array, axis=0)   # (B,)
        else:
            kappa_normalized_mean = np.zeros(batch_size)
            kappa_normalized_max = np.zeros(batch_size)
            kappa_normalized_std = np.zeros(batch_size)
            curvature_array = np.zeros((0, batch_size))

        # === Additional Geometric Features ===
        # Path length to direct distance ratio (inverse of straightness)
        path_efficiency_ratio = L_path_length / (direct_distance + self.eps)  # (B,)

        # Velocity consistency along path
        if n_steps > 1:
            v_magnitudes = np.linalg.norm(v_flat, axis=2)  # (T, B)
            velocity_consistency = np.std(v_magnitudes, axis=0)  # (B,) - lower is more consistent
        else:
            velocity_consistency = np.zeros(batch_size)

        return {
            # Core SiT geometric statistics
            'L_path_length': L_path_length,
            'eta_straightness': eta_straightness,
            'kappa_normalized_mean': kappa_normalized_mean,
            'kappa_normalized_max': kappa_normalized_max,
            'kappa_normalized_std': kappa_normalized_std,

            # Additional geometric features
            'direct_distance': direct_distance,
            'path_efficiency_ratio': path_efficiency_ratio,
            'velocity_consistency': velocity_consistency,

            # Raw trajectories for further analysis
            'curvature_trajectory': curvature_array,  # (T-2, B)
            'segment_lengths': segment_lengths if n_steps > 1 else np.zeros((0, batch_size))
        }

    def get_geometric_features(self, stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract geometric feature vector

        Args:
            stats_dict: Result from compute()

        Returns:
            Feature vector (N, 6) - [L, η, κ̄_mean, κ̄_max, efficiency, consistency]
        """
        return np.column_stack([
            stats_dict['L_path_length'],
            stats_dict['eta_straightness'],
            stats_dict['kappa_normalized_mean'],
            stats_dict['kappa_normalized_max'],
            stats_dict['path_efficiency_ratio'],
            stats_dict['velocity_consistency']
        ])


class HutchinsonDivergence(StatisticsComputer):
    """
    Hutchinson Estimator for Flow Divergence
    Efficiently compute ∇·v using random projections
    """

    def __init__(self, n_probes: int = 2, probe_distribution: str = "rademacher"):
        """
        Args:
            n_probes: Number of random probes for estimation
            probe_distribution: "rademacher" or "gaussian"
        """
        self.n_probes = n_probes
        self.probe_distribution = probe_distribution

    def compute(self, model, z_path: List[torch.Tensor], t_sequence: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Compute flow divergence using Hutchinson estimator

        Args:
            model: SiT model or adapter with velocity prediction capability
            z_path: Trajectory points
            t_sequence: Time points corresponding to z_path

        Returns:
            Dict containing divergence statistics
        """
        if len(z_path) != len(t_sequence):
            raise ValueError("z_path and t_sequence length mismatch")

        device = z_path[0].device if isinstance(z_path[0], torch.Tensor) else torch.device('cpu')
        batch_size = z_path[0].shape[0]

        divergence_estimates = []

        for t_idx, (z_t, t) in enumerate(zip(z_path, t_sequence)):
            if not isinstance(z_t, torch.Tensor):
                z_t = torch.tensor(z_t, device=device)
            if not isinstance(t, torch.Tensor):
                t = torch.tensor(t, device=device)

            # Force gradient requirement regardless of input state
            # This ensures we can compute gradients even if input was detached
            z_t = z_t.detach().clone().requires_grad_(True)

            # Multiple probe estimates for better accuracy
            div_estimates_t = []

            for probe_idx in range(self.n_probes):
                # Generate random probe vector
                if self.probe_distribution == "rademacher":
                    # Rademacher: ±1 with equal probability
                    r = torch.randint(0, 2, z_t.shape, device=device, dtype=z_t.dtype) * 2 - 1
                elif self.probe_distribution == "gaussian":
                    # Standard Gaussian
                    r = torch.randn_like(z_t)
                else:
                    raise ValueError(f"Unknown probe distribution: {self.probe_distribution}")

                # Forward pass through model with gradient tracking
                # COMPLETE BYPASS of @torch.inference_mode() decorator
                with torch.enable_grad():
                    z_t.requires_grad_(True)
                    t_batch = torch.full((batch_size,), float(t), device=device, dtype=z_t.dtype)

                    if hasattr(model, 'model') and hasattr(model, 'cfg_scale'):
                        # SiTAdapter: Completely reproduce _forward_try logic without @inference_mode
                        try:
                            # Create y_default like SiTAdapter does
                            y_default = torch.zeros(batch_size, dtype=torch.long, device=device)

                            # Try different call signatures like SiTAdapter._forward_try
                            candidates = [
                                # Try with cfg_scale
                                {"args": (z_t, t_batch, y_default, model.cfg_scale), "kwargs": {}},
                                {"args": (z_t, t_batch, y_default), "kwargs": {"cfg_scale": model.cfg_scale}},
                                # Try without cfg_scale
                                {"args": (z_t, t_batch, y_default), "kwargs": {}},
                                # Try keyword variants
                                {"args": (), "kwargs": {"x": z_t, "t": t_batch, "y": y_default, "cfg_scale": model.cfg_scale}},
                                {"args": (), "kwargs": {"x": z_t, "t": t_batch, "y": y_default}},
                            ]

                            last_error = None
                            for cand in candidates:
                                try:
                                    v = model.model(*cand["args"], **cand["kwargs"])
                                    break  # Success!
                                except Exception as e:
                                    last_error = e
                                    continue
                            else:
                                # All candidates failed
                                raise RuntimeError(f"All model call candidates failed. Last error: {last_error}")

                        except Exception as e:
                            print(f"[DEBUG] Complete model bypass failed: {e}")
                            # Final fallback: return zero velocity (divergence will be 0)
                            v = torch.zeros_like(z_t, requires_grad=True)
                    else:
                        # Direct model call
                        v = model(z_t, t_batch)

                # Debug: Check if v has gradient
                if not v.requires_grad:
                    print(f"[DEBUG] Warning: velocity output doesn't require grad at t={t}")

                # Compute vector-Jacobian product: r^T ∇v
                try:
                    vjp = torch.autograd.grad(
                        outputs=v,
                        inputs=z_t,
                        grad_outputs=r,
                        create_graph=False,
                        retain_graph=True,
                        only_inputs=True
                    )[0]

                    # Trace estimate: tr(∇v) ≈ r^T ∇v r = r^T vjp
                    div_estimate = torch.sum(r * vjp, dim=(1, 2, 3))  # Sum over C, H, W → (B,)
                    div_estimates_t.append(div_estimate.detach().cpu().numpy())

                except RuntimeError as e:
                    # Fallback: zero divergence if gradient computation fails
                    print(f"Warning: Divergence computation failed at t={t}: {e}")
                    div_estimates_t.append(np.zeros(batch_size))

            # Average over probes
            div_t = np.mean(div_estimates_t, axis=0)  # (B,)
            divergence_estimates.append(div_t)

            # Clear gradients
            z_t.requires_grad_(False)

        # Convert to array: (T, B)
        divergence_trajectory = np.array(divergence_estimates)

        # Aggregate statistics
        div_mean = np.mean(divergence_trajectory, axis=0)  # (B,)
        div_std = np.std(divergence_trajectory, axis=0)    # (B,)
        div_max = np.max(divergence_trajectory, axis=0)    # (B,)
        div_min = np.min(divergence_trajectory, axis=0)    # (B,)

        return {
            'divergence_mean': div_mean,
            'divergence_std': div_std,
            'divergence_max': div_max,
            'divergence_min': div_min,
            'divergence_trajectory': divergence_trajectory  # (T, B)
        }

    def get_divergence_features(self, stats_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Extract divergence feature vector

        Args:
            stats_dict: Result from compute()

        Returns:
            Feature vector (N, 4) - [div_mean, div_std, div_max, div_min]
        """
        return np.column_stack([
            stats_dict['divergence_mean'],
            stats_dict['divergence_std'],
            stats_dict['divergence_max'],
            stats_dict['divergence_min']
        ])


def normalize_features(features: np.ndarray, feature_type: str, image_size: int = 256) -> np.ndarray:
    """
    Normalize features for scale invariance

    Args:
        features: Feature matrix (N, D)
        feature_type: "basic", "geometric", "divergence"
        image_size: Image resolution for normalization

    Returns:
        Normalized features
    """
    if feature_type == "basic":
        # Basic DiffPath features: standardize
        return (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-10)

    elif feature_type == "geometric":
        # Geometric features: different normalization strategies
        normalized = features.copy()

        # Path length: normalize by image diagonal
        if features.shape[1] > 0:  # L_path_length
            diagonal = np.sqrt(image_size * image_size * features.shape[1] if features.ndim > 1 else image_size * image_size)
            normalized[:, 0] = features[:, 0] / diagonal

        # Straightness: already in [0,1], no normalization needed
        # Curvature: standardize
        if features.shape[1] > 2:
            for i in range(2, min(5, features.shape[1])):  # kappa features
                col = features[:, i]
                normalized[:, i] = (col - np.mean(col)) / (np.std(col) + 1e-10)

        return normalized

    elif feature_type == "divergence":
        # Divergence features: standardize
        return (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-10)

    else:
        raise ValueError(f"Unknown feature type: {feature_type}")