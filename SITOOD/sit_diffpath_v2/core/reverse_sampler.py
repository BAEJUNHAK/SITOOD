"""
Enhanced Reverse Sampler for SiT-DiffPath v2
=============================================

Improved version with better integration methods and trajectory tracking
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from tqdm import tqdm


class SiTReverseSamplerV2:
    """
    Enhanced SiT reverse sampler with improved trajectory tracking
    """

    def __init__(
        self,
        sit_adapter,
        n_steps: int = 50,
        device: str = "auto",
        integration_method: str = "heun"
    ):
        """
        Args:
            sit_adapter: SiTAdapter instance
            n_steps: Number of sampling steps
            device: Device ("auto", "cuda", "cpu")
            integration_method: "euler", "heun", "rk4"
        """
        self.sit_adapter = sit_adapter
        self.n_steps = n_steps
        self.integration_method = integration_method

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def sample_trajectory_with_velocities(
        self,
        x0: torch.Tensor,
        return_full_trajectory: bool = True,
        show_progress: bool = False,
        enable_grad: bool = False
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Sample complete trajectory from x0 to noise with velocity tracking

        Args:
            x0: Starting images (B, C, H, W)
            return_full_trajectory: Return all intermediate points
            show_progress: Show progress bar
            enable_grad: Enable gradient computation (needed for divergence)

        Returns:
            (z_path, v_path): Lists of trajectory points and velocities
        """
        x0 = x0.to(self.device)
        batch_size = x0.shape[0]

        # Time sequence: 0 (clean) → 1 (noise)
        t_sequence = torch.linspace(0.001, 0.999, self.n_steps, device=self.device)

        z_path = []
        v_path = []
        x_t = x0.clone()

        if return_full_trajectory:
            # For divergence computation, keep gradients
            if enable_grad:
                z_path.append(x_t.clone())
            else:
                z_path.append(x_t.detach().clone())

        iterator = tqdm(enumerate(t_sequence), total=len(t_sequence),
                       desc="SiT Trajectory Sampling") if show_progress else enumerate(t_sequence)

        # Conditionally use no_grad based on enable_grad parameter
        context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
        with context_manager:
            for i, t in iterator:
                t_batch = torch.full((batch_size,), t, device=self.device, dtype=x0.dtype)

                # Predict velocity at current state
                v_pred = self.sit_adapter.predict(x_t, t_batch)
                # For divergence computation, keep gradients in velocities too
                if enable_grad:
                    v_path.append(v_pred.clone())
                else:
                    v_path.append(v_pred.detach().clone())

                # Integration step (if not last step)
                if i < len(t_sequence) - 1:
                    dt = t_sequence[i+1] - t

                    if self.integration_method == "euler":
                        x_t = x_t + v_pred * dt

                    elif self.integration_method == "heun":
                        # Heun's method (improved Euler)
                        x_t_temp = x_t + v_pred * dt
                        t_next = torch.full((batch_size,), t_sequence[i+1],
                                          device=self.device, dtype=x0.dtype)
                        v_pred_next = self.sit_adapter.predict(x_t_temp, t_next)
                        x_t = x_t + 0.5 * (v_pred + v_pred_next) * dt

                    elif self.integration_method == "rk4":
                        # Runge-Kutta 4th order
                        k1 = v_pred
                        k2 = self.sit_adapter.predict(x_t + 0.5 * dt * k1,
                                                     t_batch + 0.5 * dt)
                        k3 = self.sit_adapter.predict(x_t + 0.5 * dt * k2,
                                                     t_batch + 0.5 * dt)
                        k4 = self.sit_adapter.predict(x_t + dt * k3, t_batch + dt)
                        x_t = x_t + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

                    else:
                        raise ValueError(f"Unknown integration method: {self.integration_method}")

                    if return_full_trajectory:
                        # For divergence computation, keep gradients
                        if enable_grad:
                            z_path.append(x_t.clone())
                        else:
                            z_path.append(x_t.detach().clone())

        return z_path, v_path

    def sample_partial_trajectory(
        self,
        x0: torch.Tensor,
        t_end: float = 0.5,
        show_progress: bool = False
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Sample partial trajectory up to t_end

        Args:
            x0: Starting images
            t_end: End time (0 < t_end < 1)
            show_progress: Show progress bar

        Returns:
            (z_path, v_path): Partial trajectory and velocities
        """
        x0 = x0.to(self.device)
        batch_size = x0.shape[0]

        # Partial time sequence
        n_partial_steps = max(1, int(self.n_steps * t_end))
        t_sequence = torch.linspace(0.001, t_end, n_partial_steps, device=self.device)

        z_path = [x0.clone()]
        v_path = []
        x_t = x0.clone()

        iterator = tqdm(enumerate(t_sequence), total=len(t_sequence),
                       desc=f"Partial Trajectory (t={t_end})") if show_progress else enumerate(t_sequence)

        with torch.no_grad():
            for i, t in iterator:
                t_batch = torch.full((batch_size,), t, device=self.device, dtype=x0.dtype)
                v_pred = self.sit_adapter.predict(x_t, t_batch)
                v_path.append(v_pred.detach().clone())

                if i < len(t_sequence) - 1:
                    dt = t_sequence[i+1] - t
                    if self.integration_method == "heun":
                        x_t_temp = x_t + v_pred * dt
                        t_next = torch.full((batch_size,), t_sequence[i+1],
                                          device=self.device, dtype=x0.dtype)
                        v_pred_next = self.sit_adapter.predict(x_t_temp, t_next)
                        x_t = x_t + 0.5 * (v_pred + v_pred_next) * dt
                    else:
                        x_t = x_t + v_pred * dt

                    z_path.append(x_t.detach().clone())

        return z_path, v_path

    def compute_path_statistics_realtime(
        self,
        x0: torch.Tensor,
        statistics_computers: List,
        show_progress: bool = False
    ) -> List[dict]:
        """
        Compute statistics during trajectory sampling (memory efficient)

        Args:
            x0: Starting images
            statistics_computers: List of statistics computer instances
            show_progress: Show progress bar

        Returns:
            List of statistics dictionaries
        """
        # Check if we need gradient-enabled trajectory for Hutchinson divergence
        has_divergence = any(computer.__class__.__name__ == 'HutchinsonDivergence' for computer in statistics_computers)

        # First pass: collect trajectory (with gradients if needed)
        if has_divergence:
            # For divergence, we need gradient-enabled trajectory
            z_path_grad, v_path_grad = self.sample_trajectory_with_velocities(
                x0, return_full_trajectory=True, show_progress=show_progress, enable_grad=True
            )
            # Also collect non-gradient trajectory for other statistics
            z_path, v_path = self.sample_trajectory_with_velocities(
                x0, return_full_trajectory=True, show_progress=False, enable_grad=False
            )
        else:
            # Standard trajectory for non-divergence statistics
            z_path, v_path = self.sample_trajectory_with_velocities(
                x0, return_full_trajectory=True, show_progress=show_progress, enable_grad=False
            )

        # Second pass: compute statistics
        results = []
        for computer in statistics_computers:
            if hasattr(computer, 'compute'):
                if computer.__class__.__name__ == 'BasicDiffPathStatistics':
                    stats = computer.compute(v_path)
                elif computer.__class__.__name__ == 'SiTGeometricStatistics':
                    stats = computer.compute(z_path, v_path)
                elif computer.__class__.__name__ == 'HutchinsonDivergence':
                    t_sequence = torch.linspace(0.001, 0.999, len(z_path_grad), device=self.device)
                    stats = computer.compute(self.sit_adapter, z_path_grad, t_sequence)
                else:
                    stats = computer.compute(z_path, v_path)
                results.append(stats)
            else:
                print(f"Warning: {computer.__class__.__name__} has no compute method")
                results.append({})

        return results

    def analyze_trajectory_quality(
        self,
        x0: torch.Tensor,
        show_progress: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Analyze trajectory quality metrics

        Args:
            x0: Starting images
            show_progress: Show progress bar

        Returns:
            Quality metrics dictionary
        """
        z_path, v_path = self.sample_trajectory_with_velocities(
            x0, return_full_trajectory=True, show_progress=show_progress
        )

        # Convert to tensors for analysis
        z_tensor = torch.stack(z_path)  # (T, B, C, H, W)
        v_tensor = torch.stack(v_path)  # (T, B, C, H, W)

        # Quality metrics
        with torch.no_grad():
            # 1. Velocity smoothness
            if len(v_path) > 1:
                v_diff = v_tensor[1:] - v_tensor[:-1]
                velocity_smoothness = torch.mean(torch.norm(v_diff.flatten(2), dim=2))
            else:
                velocity_smoothness = torch.tensor(0.0)

            # 2. Path smoothness
            if len(z_path) > 2:
                z_diff1 = z_tensor[1:] - z_tensor[:-1]
                z_diff2 = z_diff1[1:] - z_diff1[:-1]
                path_smoothness = torch.mean(torch.norm(z_diff2.flatten(2), dim=2))
            else:
                path_smoothness = torch.tensor(0.0)

            # 3. Numerical stability (check for NaN/Inf)
            has_nan = torch.isnan(z_tensor).any() or torch.isnan(v_tensor).any()
            has_inf = torch.isinf(z_tensor).any() or torch.isinf(v_tensor).any()

        return {
            'velocity_smoothness': velocity_smoothness,
            'path_smoothness': path_smoothness,
            'has_numerical_issues': has_nan or has_inf,
            'final_z_norm': torch.norm(z_tensor[-1].flatten(1), dim=1).mean(),
            'trajectory_length': len(z_path)
        }