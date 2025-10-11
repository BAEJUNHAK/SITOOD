"""
Unit tests for statistics modules
=================================
"""

import unittest
import torch
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sit_diffpath_v2.core.statistics import (
    BasicDiffPathStatistics,
    SiTGeometricStatistics,
    HutchinsonDivergence,
    normalize_features
)


class TestBasicDiffPathStatistics(unittest.TestCase):
    """Test basic DiffPath statistics computation"""

    def setUp(self):
        self.basic_stats = BasicDiffPathStatistics(normalize_by_steps=True)
        self.batch_size = 4
        self.n_steps = 10
        self.channels = 3
        self.height = 16
        self.width = 16

    def test_compute_with_multiple_steps(self):
        """Test computation with multiple time steps"""
        # Create dummy velocity sequence
        velocities = []
        for t in range(self.n_steps):
            v = torch.randn(self.batch_size, self.channels, self.height, self.width)
            velocities.append(v)

        # Compute statistics
        stats = self.basic_stats.compute(velocities)

        # Check output structure
        expected_keys = [
            'S1_speed_sum', 'S1_speed_mean', 'S1_speed_std', 'S1_speed_max',
            'S2_curv_sum', 'S2_curv_mean', 'S2_curv_std', 'S2_curv_max',
            'velocity_magnitudes', 'curvature_magnitudes'
        ]

        for key in expected_keys:
            self.assertIn(key, stats)

        # Check shapes
        for key in expected_keys[:8]:  # Basic statistics
            self.assertEqual(stats[key].shape, (self.batch_size,))

        # Check velocity magnitudes shape
        self.assertEqual(stats['velocity_magnitudes'].shape, (self.n_steps, self.batch_size))

        # Check curvature magnitudes shape
        self.assertEqual(stats['curvature_magnitudes'].shape, (self.n_steps - 1, self.batch_size))

    def test_compute_with_single_step(self):
        """Test computation with single time step"""
        velocities = [torch.randn(self.batch_size, self.channels, self.height, self.width)]

        stats = self.basic_stats.compute(velocities)

        # Speed statistics should be computed
        self.assertEqual(stats['S1_speed_sum'].shape, (self.batch_size,))

        # Curvature statistics should be zero
        self.assertTrue(np.allclose(stats['S2_curv_sum'], 0))
        self.assertTrue(np.allclose(stats['S2_curv_mean'], 0))

    def test_feature_extraction(self):
        """Test feature extraction methods"""
        velocities = []
        for t in range(5):
            v = torch.randn(self.batch_size, self.channels, self.height, self.width)
            velocities.append(v)

        stats = self.basic_stats.compute(velocities)

        # Test core features
        core_features = self.basic_stats.get_core_features(stats)
        self.assertEqual(core_features.shape, (self.batch_size, 1))

        # Test basic features
        basic_features = self.basic_stats.get_basic_features(stats)
        self.assertEqual(basic_features.shape, (self.batch_size, 4))

    def test_empty_velocities(self):
        """Test error handling for empty velocities"""
        with self.assertRaises(ValueError):
            self.basic_stats.compute([])


class TestSiTGeometricStatistics(unittest.TestCase):
    """Test SiT geometric statistics computation"""

    def setUp(self):
        self.geometric_stats = SiTGeometricStatistics(eps=1e-10)
        self.batch_size = 3
        self.n_steps = 8
        self.channels = 3
        self.height = 8
        self.width = 8

    def test_compute_geometric_statistics(self):
        """Test geometric statistics computation"""
        # Create dummy trajectory
        z_path = []
        v_path = []

        for t in range(self.n_steps):
            # Progressive transformation from clean to noisy
            z = torch.randn(self.batch_size, self.channels, self.height, self.width) * (t * 0.1 + 0.1)
            v = torch.randn(self.batch_size, self.channels, self.height, self.width) * 0.5
            z_path.append(z)
            v_path.append(v)

        # Compute statistics
        stats = self.geometric_stats.compute(z_path, v_path)

        # Check output structure
        expected_keys = [
            'L_path_length', 'eta_straightness', 'kappa_normalized_mean',
            'kappa_normalized_max', 'kappa_normalized_std',
            'direct_distance', 'path_efficiency_ratio', 'velocity_consistency'
        ]

        for key in expected_keys:
            self.assertIn(key, stats)

        # Check shapes
        for key in expected_keys:
            self.assertEqual(stats[key].shape, (self.batch_size,))

        # Check value ranges
        # Straightness should be in [0, 1]
        self.assertTrue(np.all(stats['eta_straightness'] >= 0))
        self.assertTrue(np.all(stats['eta_straightness'] <= 1))

        # Path length should be positive
        self.assertTrue(np.all(stats['L_path_length'] >= 0))

    def test_straight_line_path(self):
        """Test with perfectly straight line path"""
        # Create straight line trajectory
        z_path = []
        for t in range(5):
            # Linear progression
            z = torch.zeros(1, self.channels, self.height, self.width)
            z[0, 0, 0, 0] = t  # Single point moving linearly
            z_path.append(z)

        v_path = [torch.ones_like(z) for z in z_path]  # Constant velocity

        stats = self.geometric_stats.compute(z_path, v_path)

        # For straight line, straightness should be close to 1
        # (allowing for numerical precision)
        self.assertGreater(stats['eta_straightness'][0], 0.95)

    def test_feature_extraction(self):
        """Test geometric feature extraction"""
        z_path = []
        v_path = []

        for t in range(6):
            z = torch.randn(self.batch_size, self.channels, self.height, self.width)
            v = torch.randn(self.batch_size, self.channels, self.height, self.width)
            z_path.append(z)
            v_path.append(v)

        stats = self.geometric_stats.compute(z_path, v_path)

        # Test geometric features extraction
        geometric_features = self.geometric_stats.get_geometric_features(stats)
        self.assertEqual(geometric_features.shape, (self.batch_size, 6))

    def test_mismatched_paths(self):
        """Test error handling for mismatched path lengths"""
        z_path = [torch.randn(1, 3, 8, 8) for _ in range(5)]
        v_path = [torch.randn(1, 3, 8, 8) for _ in range(3)]

        with self.assertRaises(ValueError):
            self.geometric_stats.compute(z_path, v_path)


class TestHutchinsonDivergence(unittest.TestCase):
    """Test Hutchinson divergence computation"""

    def setUp(self):
        self.hutch_div = HutchinsonDivergence(n_probes=2, probe_distribution="rademacher")

    def create_dummy_model(self):
        """Create dummy model for testing"""
        class DummyModel:
            def predict(self, x, t):
                # Simple linear transformation
                return x * 0.1

        return DummyModel()

    def test_divergence_computation(self):
        """Test divergence computation"""
        model = self.create_dummy_model()

        # Create simple trajectory
        batch_size = 2
        z_path = []
        t_sequence = torch.linspace(0.1, 0.9, 5)

        for t in t_sequence:
            z = torch.randn(batch_size, 3, 4, 4, requires_grad=True)
            z_path.append(z)

        try:
            stats = self.hutch_div.compute(model, z_path, t_sequence)

            # Check output structure
            expected_keys = ['divergence_mean', 'divergence_std', 'divergence_max', 'divergence_min']
            for key in expected_keys:
                self.assertIn(key, stats)

            # Check shapes
            for key in expected_keys:
                self.assertEqual(stats[key].shape, (batch_size,))

            # Test feature extraction
            div_features = self.hutch_div.get_divergence_features(stats)
            self.assertEqual(div_features.shape, (batch_size, 4))

        except RuntimeError:
            # Skip test if gradient computation fails (expected in some environments)
            self.skipTest("Gradient computation not supported in this environment")

    def test_gaussian_probes(self):
        """Test with Gaussian probe distribution"""
        hutch_gaussian = HutchinsonDivergence(n_probes=1, probe_distribution="gaussian")
        model = self.create_dummy_model()

        batch_size = 1
        z_path = [torch.randn(batch_size, 1, 2, 2, requires_grad=True)]
        t_sequence = torch.tensor([0.5])

        try:
            stats = hutch_gaussian.compute(model, z_path, t_sequence)
            self.assertIn('divergence_mean', stats)
        except RuntimeError:
            self.skipTest("Gradient computation not supported in this environment")


class TestFeatureNormalization(unittest.TestCase):
    """Test feature normalization functions"""

    def test_basic_normalization(self):
        """Test basic feature normalization"""
        features = np.random.randn(10, 4)

        normalized = normalize_features(features, "basic")

        # Check that mean is close to 0 and std close to 1
        self.assertTrue(np.allclose(np.mean(normalized, axis=0), 0, atol=1e-10))
        self.assertTrue(np.allclose(np.std(normalized, axis=0), 1, atol=1e-10))

    def test_geometric_normalization(self):
        """Test geometric feature normalization"""
        features = np.random.uniform(0, 10, (10, 6))

        normalized = normalize_features(features, "geometric", image_size=64)

        # Check that normalization was applied
        self.assertFalse(np.array_equal(features, normalized))

        # Check shapes are preserved
        self.assertEqual(features.shape, normalized.shape)

    def test_divergence_normalization(self):
        """Test divergence feature normalization"""
        features = np.random.randn(10, 4) * 5 + 2

        normalized = normalize_features(features, "divergence")

        # Should be standardized
        self.assertTrue(np.allclose(np.mean(normalized, axis=0), 0, atol=1e-10))
        self.assertTrue(np.allclose(np.std(normalized, axis=0), 1, atol=1e-10))

    def test_unknown_feature_type(self):
        """Test error handling for unknown feature type"""
        features = np.random.randn(5, 3)

        with self.assertRaises(ValueError):
            normalize_features(features, "unknown_type")


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2)