"""
SiT-DiffPath v2 Unified OOD Detection System
============================================

Implements Phase 1 & 2 with hybrid approach:
- Phase 1: Basic DiffPath statistics (S^(1), S^(2))
- Phase 2: SiT-specific geometric statistics (L, η, κ̄, divergence)
- Ensemble scoring with adaptive weighting
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Union, Any, Tuple
from sklearn.neighbors import KernelDensity
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
import pickle
import json
from tqdm import tqdm

from .reverse_sampler import SiTReverseSamplerV2
from .statistics import (
    BasicDiffPathStatistics,
    SiTGeometricStatistics,
    HutchinsonDivergence,
    normalize_features
)


class SiTDiffPathV2:
    """
    Enhanced SiT-DiffPath OOD Detection System v2

    Key improvements:
    - Hybrid statistics: Basic + Geometric + Divergence
    - Adaptive ensemble weighting
    - Efficient batch processing
    - Better normalization strategies
    """

    def __init__(
        self,
        sit_adapter,
        n_steps: int = 20,
        integration_method: str = "heun",
        use_geometric: bool = True,
        use_divergence: bool = False,  # Optional due to computational cost
        divergence_n_probes: int = 2,
        device: str = "auto"
    ):
        """
        Args:
            sit_adapter: SiTAdapter instance
            n_steps: Number of sampling steps
            integration_method: "euler", "heun", "rk4"
            use_geometric: Enable SiT-specific geometric statistics
            use_divergence: Enable Hutchinson divergence (expensive)
            divergence_n_probes: Number of probes for divergence estimation
            device: Device selection
        """
        self.sit_adapter = sit_adapter
        self.n_steps = n_steps
        self.integration_method = integration_method
        self.use_geometric = use_geometric
        self.use_divergence = use_divergence

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize components
        self.reverse_sampler = SiTReverseSamplerV2(
            sit_adapter=sit_adapter,
            n_steps=n_steps,
            device=device,
            integration_method=integration_method
        )

        # Statistics computers
        self.basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)
        if use_geometric:
            self.geometric_stats = SiTGeometricStatistics(eps=1e-10)
        if use_divergence:
            self.divergence_stats = HutchinsonDivergence(
                n_probes=divergence_n_probes,
                probe_distribution="rademacher"
            )

        # Trained models for different feature types
        self.models = {
            'kde_1d': None,      # Core 1D feature (S^(2))
            'gmm_basic': None,   # Basic 4D features
            'gmm_hybrid': None   # Full hybrid features
        }

        # Feature normalization parameters
        self.feature_scalers = {}
        self.feature_stats = {}

        # Ensemble weights (learned from validation data)
        self.ensemble_weights = {
            'kde_1d': 0.3,
            'gmm_basic': 0.3,
            'gmm_hybrid': 0.4
        }

        # Training metadata
        self.is_fitted = False
        self.fit_info = {}

    def extract_statistics(
        self,
        images: torch.Tensor,
        space: str = "latent",
        vae = None,
        batch_size: Optional[int] = None,
        show_progress: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Extract all statistics from images

        Args:
            images: Input images (N, C, H, W)
            space: "pixel" or "latent"
            vae: VAE model for latent space processing
            batch_size: Batch size for processing
            show_progress: Show progress bars

        Returns:
            Combined statistics dictionary
        """
        if images.dim() != 4:
            raise ValueError(f"Expected 4D tensor (N,C,H,W), got {images.dim()}D")

        if batch_size is None:
            batch_size = min(16, len(images))

        print(f"[INFO] Extracting statistics from {len(images)} images...")
        print(f"[INFO] Configuration: space={space}, geometric={self.use_geometric}, divergence={self.use_divergence}")

        # Import tqdm for progress bars
        from tqdm import tqdm

        all_stats = {
            # Basic statistics
            'S1_speed_sum': [], 'S1_speed_mean': [], 'S1_speed_std': [], 'S1_speed_max': [],
            'S2_curv_sum': [], 'S2_curv_mean': [], 'S2_curv_std': [], 'S2_curv_max': []
        }

        if self.use_geometric:
            geo_keys = ['L_path_length', 'eta_straightness', 'kappa_normalized_mean',
                       'kappa_normalized_max', 'kappa_normalized_std', 'path_efficiency_ratio',
                       'velocity_consistency']
            for key in geo_keys:
                all_stats[key] = []

        if self.use_divergence:
            div_keys = ['divergence_mean', 'divergence_std', 'divergence_max', 'divergence_min']
            for key in div_keys:
                all_stats[key] = []

        # Process in batches
        n_batches = (len(images) + batch_size - 1) // batch_size
        iterator = tqdm(range(n_batches), desc="Processing batches") if show_progress else range(n_batches)

        for batch_idx in iterator:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(images))
            batch_images = images[start_idx:end_idx].to(self.device)

            # Preprocessing (same as SiT training)
            if space == "latent" and vae is not None:
                with torch.no_grad():
                    # Same as SiT: vae.encode(x).latent_dist.sample().mul_(0.18215)
                    base = vae.encode(batch_images).latent_dist.sample().mul_(0.18215)
            elif space == "pixel":
                base = batch_images
            else:
                raise ValueError("space='latent' requires vae parameter")

            base = base.to(self.device)

            # Extract trajectory and velocities
            z_path, v_path = self.reverse_sampler.sample_trajectory_with_velocities(
                base, return_full_trajectory=True, show_progress=False
            )

            # Compute basic statistics
            basic_results = self.basic_stats.compute(v_path)
            for key in ['S1_speed_sum', 'S1_speed_mean', 'S1_speed_std', 'S1_speed_max',
                       'S2_curv_sum', 'S2_curv_mean', 'S2_curv_std', 'S2_curv_max']:
                all_stats[key].append(basic_results[key])

            # Compute geometric statistics
            if self.use_geometric and hasattr(self, 'geometric_stats'):
                geo_results = self.geometric_stats.compute(z_path, v_path)
                for key in geo_keys:
                    all_stats[key].append(geo_results[key])
            elif self.use_geometric and not hasattr(self, 'geometric_stats'):
                print("[WARNING] Geometric enabled but geometric_stats not initialized")

            # Compute divergence statistics
            if self.use_divergence and hasattr(self, 'divergence_stats'):
                t_sequence = torch.linspace(0.001, 0.999, len(z_path), device=self.device)
                div_results = self.divergence_stats.compute(self.sit_adapter, z_path, t_sequence)
                for key in div_keys:
                    all_stats[key].append(div_results[key])
            elif self.use_divergence and not hasattr(self, 'divergence_stats'):
                print("[WARNING] Divergence enabled but divergence_stats not initialized")

        # Concatenate batch results
        final_stats = {}
        for key, value_list in all_stats.items():
            if value_list:  # Check if list is not empty
                final_stats[key] = np.concatenate(value_list, axis=0)

        print(f"[INFO] Statistics extraction complete. Shape: {len(final_stats)} features, {len(images)} samples")
        return final_stats

    def fit(
        self,
        id_train_images: torch.Tensor,
        id_val_images: Optional[torch.Tensor] = None,
        ood_val_images: Optional[torch.Tensor] = None,
        space: str = "latent",
        vae = None,
        batch_size: int = 16,
        show_progress: bool = True,
        **kwargs
    ):
        """
        Fit OOD detection models

        Args:
            id_train_images: ID training images
            id_val_images: ID validation images (for weight learning)
            ood_val_images: OOD validation images (for weight learning)
            space: "pixel" or "latent"
            vae: VAE model
            batch_size: Batch size
            show_progress: Show progress
        """
        print("[INFO] ===== SiT-DiffPath v2 Training Started =====")

        # Extract training statistics
        print("[INFO] Phase 1: Extracting training statistics...")
        train_stats = self.extract_statistics(
            id_train_images, space=space, vae=vae,
            batch_size=batch_size, show_progress=show_progress
        )

        # Prepare feature vectors
        print("[INFO] Phase 2: Preparing feature vectors...")

        # 1D core feature (traditional DiffPath)
        core_feature = train_stats['S2_curv_sum'].reshape(-1, 1)

        # Basic 4D features
        basic_features = np.column_stack([
            train_stats['S1_speed_sum'],
            train_stats['S1_speed_std'],
            train_stats['S2_curv_sum'],
            train_stats['S2_curv_std']
        ])

        # Hybrid features (basic + geometric + divergence)
        hybrid_components = [basic_features]

        if self.use_geometric:
            geo_features = np.column_stack([
                train_stats['L_path_length'],
                train_stats['eta_straightness'],
                train_stats['kappa_normalized_mean'],
                train_stats['kappa_normalized_max'],
                train_stats['path_efficiency_ratio'],
                train_stats['velocity_consistency']
            ])
            hybrid_components.append(geo_features)

        if self.use_divergence:
            div_features = np.column_stack([
                train_stats['divergence_mean'],
                train_stats['divergence_std'],
                train_stats['divergence_max'],
                train_stats['divergence_min']
            ])
            hybrid_components.append(div_features)

        hybrid_features = np.column_stack(hybrid_components)

        print(f"[INFO] Feature dimensions: core={core_feature.shape[1]}, "
              f"basic={basic_features.shape[1]}, hybrid={hybrid_features.shape[1]}")

        # Normalize features
        print("[INFO] Phase 3: Feature normalization...")
        basic_features_norm = normalize_features(basic_features, "basic")
        hybrid_features_norm = normalize_features(hybrid_features, "geometric")

        # Train models
        print("[INFO] Phase 4: Training statistical models...")

        # 1D KDE
        print("[INFO] Training 1D KDE...")
        self.models['kde_1d'] = KernelDensity(kernel="gaussian", bandwidth=5.0).fit(core_feature)

        # Basic GMM - Adjust components based on sample size
        n_basic_components = max(1, min(10, len(basic_features_norm) // 20))  # Ensure at least 1 component
        print(f"[INFO] Training basic GMM with {n_basic_components} components...")
        try:
            basic_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("gmm", GaussianMixture(
                    n_components=n_basic_components,
                    covariance_type='diag',
                    reg_covar=1e-3,  # Increased regularization
                    random_state=42
                ))
            ])
            self.models['gmm_basic'] = basic_pipeline.fit(basic_features_norm)
        except ValueError as e:
            print(f"[WARNING] Basic GMM failed: {e}. Using single component fallback.")
            basic_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("gmm", GaussianMixture(n_components=1, reg_covar=1e-2, random_state=42))
            ])
            self.models['gmm_basic'] = basic_pipeline.fit(basic_features_norm)

        # Hybrid GMM - More conservative for high-dimensional features
        n_hybrid_components = max(1, min(5, len(hybrid_features_norm) // 30))  # Ensure at least 1 component
        print(f"[INFO] Training hybrid GMM with {n_hybrid_components} components...")
        try:
            hybrid_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("gmm", GaussianMixture(
                    n_components=n_hybrid_components,
                    covariance_type='diag',
                    reg_covar=1e-2,  # Higher regularization for high-dimensional data
                    random_state=42
                ))
            ])
            self.models['gmm_hybrid'] = hybrid_pipeline.fit(hybrid_features_norm)
        except ValueError as e:
            print(f"[WARNING] Hybrid GMM failed: {e}. Using single component fallback.")
            hybrid_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("gmm", GaussianMixture(n_components=1, reg_covar=1e-1, random_state=42))
            ])
            self.models['gmm_hybrid'] = hybrid_pipeline.fit(hybrid_features_norm)

        # Learn ensemble weights if validation data provided
        if id_val_images is not None and ood_val_images is not None:
            print("[INFO] Phase 5: Learning ensemble weights...")
            self._learn_ensemble_weights(id_val_images, ood_val_images, space, vae, batch_size)

        # Store training metadata
        self.feature_stats = {
            'core_feature_shape': core_feature.shape,
            'basic_features_shape': basic_features.shape,
            'hybrid_features_shape': hybrid_features.shape,
            'use_geometric': self.use_geometric,
            'use_divergence': self.use_divergence
        }

        self.fit_info = {
            'n_samples': len(id_train_images),
            'space': space,
            'n_steps': self.n_steps,
            'integration_method': self.integration_method,
            'feature_dimensions': {
                'core': core_feature.shape[1],
                'basic': basic_features.shape[1],
                'hybrid': hybrid_features.shape[1]
            },
            'ensemble_weights': self.ensemble_weights.copy()
        }

        self.is_fitted = True
        print("[INFO] ===== SiT-DiffPath v2 Training Complete =====")

    def _learn_ensemble_weights(self, id_val_images, ood_val_images, space, vae, batch_size):
        """Learn optimal ensemble weights from validation data"""
        print("[INFO] Computing validation scores for weight learning...")

        # Get validation scores
        id_scores = self._compute_individual_scores(id_val_images, space, vae, batch_size)
        ood_scores = self._compute_individual_scores(ood_val_images, space, vae, batch_size)

        # Compute mutual information for each score type
        weights = {}
        total_mi = 0

        for score_type in ['kde_1d', 'gmm_basic', 'gmm_hybrid']:
            if score_type in id_scores and score_type in ood_scores:
                # Combine ID and OOD scores
                X = np.concatenate([id_scores[score_type], ood_scores[score_type]]).reshape(-1, 1)
                y = np.concatenate([np.zeros(len(id_scores[score_type])),
                                  np.ones(len(ood_scores[score_type]))])

                # Compute mutual information
                mi = mutual_info_classif(X, y)[0]
                weights[score_type] = mi
                total_mi += mi

                print(f"[INFO] {score_type} mutual information: {mi:.4f}")

        # Normalize weights
        if total_mi > 0:
            for key in weights:
                weights[key] /= total_mi
            self.ensemble_weights = weights
            print(f"[INFO] Learned ensemble weights: {self.ensemble_weights}")
        else:
            print("[INFO] Warning: Could not learn weights, using default")

    def _compute_individual_scores(self, images, space, vae, batch_size, show_progress=False):
        """Compute individual model scores for ensemble weight learning"""
        stats = self.extract_statistics(images, space=space, vae=vae,
                                      batch_size=batch_size, show_progress=show_progress)

        scores = {}

        # 1D KDE score
        if self.models['kde_1d'] is not None:
            core_feature = stats['S2_curv_sum'].reshape(-1, 1)
            scores['kde_1d'] = -self.models['kde_1d'].score_samples(core_feature)

        # Basic GMM score
        if self.models['gmm_basic'] is not None:
            basic_features = np.column_stack([
                stats['S1_speed_sum'], stats['S1_speed_std'],
                stats['S2_curv_sum'], stats['S2_curv_std']
            ])
            basic_features_norm = normalize_features(basic_features, "basic")
            scores['gmm_basic'] = -self.models['gmm_basic'].score_samples(basic_features_norm)

        # Hybrid GMM score
        if self.models['gmm_hybrid'] is not None:
            hybrid_components = [np.column_stack([
                stats['S1_speed_sum'], stats['S1_speed_std'],
                stats['S2_curv_sum'], stats['S2_curv_std']
            ])]

            if self.use_geometric:
                geo_features = np.column_stack([
                    stats['L_path_length'], stats['eta_straightness'],
                    stats['kappa_normalized_mean'], stats['kappa_normalized_max'],
                    stats['path_efficiency_ratio'], stats['velocity_consistency']
                ])
                hybrid_components.append(geo_features)

            if self.use_divergence:
                div_features = np.column_stack([
                    stats['divergence_mean'], stats['divergence_std'],
                    stats['divergence_max'], stats['divergence_min']
                ])
                hybrid_components.append(div_features)

            hybrid_features = np.column_stack(hybrid_components)
            hybrid_features_norm = normalize_features(hybrid_features, "geometric")
            scores['gmm_hybrid'] = -self.models['gmm_hybrid'].score_samples(hybrid_features_norm)

        return scores

    def score(
        self,
        test_images: torch.Tensor,
        space: str = "latent",
        vae = None,
        method: str = "ensemble",
        batch_size: int = 16,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Compute OOD scores

        Args:
            test_images: Test images
            space: "pixel" or "latent"
            vae: VAE model
            method: "kde_1d", "gmm_basic", "gmm_hybrid", "ensemble"
            batch_size: Batch size
            show_progress: Show progress

        Returns:
            OOD scores (higher = more likely OOD)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        individual_scores = self._compute_individual_scores(test_images, space, vae, batch_size)

        if method == "ensemble":
            # Weighted ensemble
            ensemble_score = np.zeros(len(test_images))
            for score_type, scores in individual_scores.items():
                weight = self.ensemble_weights.get(score_type, 0.0)
                ensemble_score += weight * scores
            return ensemble_score
        elif method in individual_scores:
            return individual_scores[method]
        else:
            raise ValueError(f"Unknown method: {method}")

    def save_model(self, save_path: str):
        """Save trained model"""
        if not self.is_fitted:
            raise RuntimeError("Cannot save untrained model")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        save_dict = {
            'models': self.models,
            'ensemble_weights': self.ensemble_weights,
            'feature_stats': self.feature_stats,
            'fit_info': self.fit_info,
            'config': {
                'n_steps': self.n_steps,
                'integration_method': self.integration_method,
                'use_geometric': self.use_geometric,
                'use_divergence': self.use_divergence
            }
        }

        with open(save_path, 'wb') as f:
            pickle.dump(save_dict, f)

        # Save metadata as JSON
        meta_path = save_path.replace('.pkl', '_meta.json')
        with open(meta_path, 'w') as f:
            json.dump(self.fit_info, f, indent=2)

        print(f"[INFO] Model saved: {save_path}")

    def load_model(self, load_path: str):
        """Load trained model"""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Model file not found: {load_path}")

        with open(load_path, 'rb') as f:
            save_dict = pickle.load(f)

        self.models = save_dict['models']
        self.ensemble_weights = save_dict['ensemble_weights']
        self.feature_stats = save_dict['feature_stats']
        self.fit_info = save_dict['fit_info']

        # Update config
        config = save_dict.get('config', {})
        self.n_steps = config.get('n_steps', self.n_steps)
        self.integration_method = config.get('integration_method', self.integration_method)
        self.use_geometric = config.get('use_geometric', self.use_geometric)
        self.use_divergence = config.get('use_divergence', self.use_divergence)

        # Reinitialize reverse sampler with loaded config
        self.reverse_sampler = SiTReverseSamplerV2(
            sit_adapter=self.sit_adapter,
            n_steps=self.n_steps,
            device=self.device,
            integration_method=self.integration_method
        )

        # Reinitialize statistics computers based on loaded config
        print(f"[DEBUG] Model config loaded: geometric={self.use_geometric}, divergence={self.use_divergence}")

        self.basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)
        print(f"[DEBUG] Basic stats initialized")

        if self.use_geometric:
            self.geometric_stats = SiTGeometricStatistics(eps=1e-10)
            print(f"[DEBUG] Geometric stats initialized: {hasattr(self, 'geometric_stats')}")
        else:
            print(f"[DEBUG] Geometric stats disabled")

        if self.use_divergence:
            self.divergence_stats = HutchinsonDivergence(
                n_probes=2,
                probe_distribution="rademacher"
            )
            print(f"[DEBUG] Divergence stats initialized: {hasattr(self, 'divergence_stats')}")
        else:
            print(f"[DEBUG] Divergence stats disabled")

        # Final verification
        print(f"[DEBUG] Final state: basic={hasattr(self, 'basic_stats')}, geometric={hasattr(self, 'geometric_stats')}, divergence={hasattr(self, 'divergence_stats')}")

        self.is_fitted = True
        print(f"[INFO] Model loaded: {load_path}")

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        if not self.is_fitted:
            return {"fitted": False}

        return {
            "fitted": True,
            "fit_info": self.fit_info,
            "feature_stats": self.feature_stats,
            "ensemble_weights": self.ensemble_weights,
            "available_methods": list(self.models.keys()) + ["ensemble"]
        }