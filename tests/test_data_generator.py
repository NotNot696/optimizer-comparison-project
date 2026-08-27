import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_generator import DataGenerator, generate_all_datasets


class TestDataGenerator(unittest.TestCase):

    def test_generate_linear_data(self):
        X, y, w_true, b_true = DataGenerator.generate_linear_data(
            n_samples=50,
            w_true=3.0,
            b_true=4.0,
            noise_std=1.5,
            seed=42
        )

        self.assertEqual(len(X), 50)
        self.assertEqual(len(y), 50)
        self.assertEqual(w_true, 3.0)
        self.assertEqual(b_true, 4.0)
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertTrue(np.all(X >= 0))
        self.assertTrue(np.all(X <= 2))

    def test_generate_polynomial_data(self):
        X, y = DataGenerator.generate_polynomial_data(
            n_samples=50,
            degree=3,
            noise_std=1.0,
            x_range=(-2, 2),
            seed=42
        )

        self.assertEqual(len(X), 50)
        self.assertEqual(len(y), 50)
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertTrue(np.all(X >= -2))
        self.assertTrue(np.all(X <= 2))

    def test_generate_high_dim_data(self):
        X, y, w_true = DataGenerator.generate_high_dim_data(
            n_samples=50,
            n_features=5,
            noise_std=0.5,
            seed=42
        )

        self.assertEqual(X.shape, (50, 5))
        self.assertEqual(len(y), 50)
        self.assertEqual(len(w_true), 5)
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertIsInstance(w_true, np.ndarray)

    def test_generate_noisy_data(self):
        X, y, w_true, b_true = DataGenerator.generate_noisy_data(
            n_samples=50,
            w_true=3.0,
            b_true=4.0,
            noise_std=3.0,
            x_range=(0, 2),
            seed=42
        )

        self.assertEqual(len(X), 50)
        self.assertEqual(len(y), 50)
        self.assertEqual(w_true, 3.0)
        self.assertEqual(b_true, 4.0)
        self.assertIsInstance(X, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertTrue(np.all(X >= 0))
        self.assertTrue(np.all(X <= 2))

    def test_normalize_data(self):
        X = np.array([1, 2, 3, 4, 5])
        y = np.array([2, 4, 6, 8, 10])

        X_norm, y_norm, X_mean, X_std = DataGenerator.normalize_data(X, y)

        self.assertAlmostEqual(np.mean(X_norm), 0, places=6)
        self.assertAlmostEqual(np.mean(y_norm), 0, places=6)
        self.assertAlmostEqual(np.std(X_norm), 1, places=6)
        self.assertAlmostEqual(np.std(y_norm), 1, places=6)
        self.assertEqual(X_mean, 3.0)
        self.assertAlmostEqual(X_std, 1.4142, places=3)  

        X_zero = np.array([0, 0, 0])
        y_zero = np.array([0, 0, 0])
        X_norm_zero, y_norm_zero, _, _ = DataGenerator.normalize_data(X_zero, y_zero)

        self.assertTrue(np.all(X_norm_zero == 0))
        self.assertTrue(np.all(y_norm_zero == 0))

    def test_generate_all_datasets(self):
        datasets = generate_all_datasets(seed=42)

        expected_keys = ["linear", "polynomial", "high_dim", "noisy"]
        self.assertListEqual(list(datasets.keys()), expected_keys)

        for key in expected_keys:
            self.assertIn("x", datasets[key])  
            self.assertIn("y", datasets[key])

            X = datasets[key]["x"]  
            y = datasets[key]["y"]
            self.assertEqual(len(X), 100)
            self.assertEqual(len(y), 100)

    def test_reproducibility(self):
        X1, y1, _, _ = DataGenerator.generate_linear_data(
            n_samples=50, seed=42
        )
        X2, y2, _, _ = DataGenerator.generate_linear_data(
            n_samples=50, seed=42
        )

        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

        X3, y3, _, _ = DataGenerator.generate_linear_data(
            n_samples=50, seed=100
        )

        self.assertFalse(np.array_equal(X1, X3))
        self.assertFalse(np.array_equal(y1, y3))


if __name__ == "__main__":
    unittest.main()