from typing import Dict, List, Optional, Tuple

import numpy as np


class DataGenerator:

    @staticmethod
    def generate_linear_data(
        n_samples: int = 100,
        w_true: float = 3.0,
        b_true: float = 4.0,
        noise_std: float = 1.5,
        x_range: Tuple[float, float] = (0, 2),
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if seed is not None:
            np.random.seed(seed)

        X = np.random.rand(n_samples) * (x_range[1] - x_range[0]) + x_range[0]

        noise = np.random.randn(n_samples) * noise_std

        y = w_true * X + b_true + noise

        return X, y, w_true, b_true

    @staticmethod
    def generate_polynomial_data(
        n_samples: int = 100,
        degree: int = 3,
        noise_std: float = 1.0,
        x_range: Tuple[float, float] = (-2, 2),
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:

        if seed is not None:
            np.random.seed(seed)

        X = np.linspace(x_range[0], x_range[1], n_samples)
        
        coeffs = np.random.randn(degree + 1) * 0.5
        coeffs[0] = 4.0

        y = np.zeros_like(X)
        for i, c in enumerate(coeffs):
            y += c * (X ** i)

        y += np.random.randn(n_samples) * noise_std

        return X, y

    @staticmethod
    def generate_high_dim_data(
        n_samples: int = 100,
        n_features: int = 10,
        noise_std: float = 0.5,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.random.randn(n_samples, n_features) * 0.5
        w_true = np.random.randn(n_features) * 0.5
        y = X @ w_true + np.random.randn(n_samples) * noise_std

        return X, y, w_true

    @staticmethod
    def generate_noisy_data(
        n_samples: int = 100,
        w_true: float = 3.0,
        b_true: float = 4.0,
        noise_std: float = 2.0,
        x_range: Tuple[float, float] = (0, 2),
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if seed is not None:
            np.random.seed(seed)

        X = np.random.rand(n_samples) * (x_range[1] - x_range[0]) + x_range[0]

        y = w_true * X + b_true + np.random.randn(n_samples) * noise_std

        return X, y, w_true, b_true

    @staticmethod
    def normalize_data(
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        X_mean = np.mean(X)
        X_std = np.std(X)
        y_mean = np.mean(y)
        y_std = np.std(y)

        X_norm = (X - X_mean) / (X_std + 1e-8)
        y_norm = (y - y_mean) / (y_std + 1e-8)

        return X_norm, y_norm, X_mean, X_std


def generate_all_datasets(
        seed: int = 42
) -> Dict[str, Dict]:
    datasets = {}

    X_linear, y_linear, w_true, b_true = DataGenerator.generate_linear_data(
        n_samples=100, seed=seed
    )
    datasets["linear"] = {
        "x" : X_linear,
        "y" : y_linear,
        "w_true": w_true,
        "b_true" : b_true
    }

    X_poly, y_poly = DataGenerator.generate_polynomial_data(
        n_samples=100, degree=3, seed=seed
    )
    datasets["polynomial"] = {
        "x": X_poly,
        "y": y_poly
    }

    X_high, y_high, w_high = DataGenerator.generate_high_dim_data(
        n_samples=100, n_features=10, seed=seed
    )
    datasets["high_dim"] = {
        "x": X_high,
        "y": y_high,
        "w_true": w_high
    }

    X_noisy, y_noisy, w_noisy, b_noisy = DataGenerator.generate_noisy_data(
        n_samples=100, noise_std=3.0, seed=seed
    )
    datasets["noisy"] = {
        "x": X_noisy,
        "y": y_noisy,
        "w_true": w_noisy,
        "b_true": b_noisy
    }

    return datasets

def get_dataset_info(dataset: Dict[str, Dict]) -> None:
    print("=" * 60)
    print("Dataset Information")
    print("=" * 60)

    for name, data in dataset.items():
        X = data["x"]
        y = data["y"]
        print(f"{name:<12}: X shape {X.shape}. y shape {y.shape}")


if __name__ == "__main__":
    print("Testing Data Generator Module")
    print("=" * 50)

    X, y, w, b = DataGenerator.generate_linear_data(n_samples=50, seed=6)
    print(f"Linear Data: X shape={X.shape}, y shape={y.shape}, w_true={w}, b_true={b}")

    datasets = generate_all_datasets(seed=6)
    get_dataset_info(datasets)