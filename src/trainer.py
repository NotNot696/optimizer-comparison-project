from typing import Dict, List, Optional, Tuple

import numpy as np

from .optimizers import Optimizer, get_optimizer


class Trainer:
    def __init__(
        self,
        optimizer: Optimizer,
        batch_size = 32,
        epochs: int = 100,
        verbose: bool = True
    ):
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.epochs = epochs
        self.verbose = verbose

        self.w = None
        self.b = None

        self.loss_history = []
        self.w_history = []
        self.b_history = []

    def _initialize_parameters(self) -> None:
        self.w = np.random.randn() * 0.5
        self.b = np.random.randn() * 0.5

    def _compute_loss(self, X: np.ndarray, y:np.ndarray) -> float:
        y_pred = self.w * X + self.b
        error = y_pred - y
        loss = np.mean(error ** 2)
        return loss

    def _compute_gradients(self, X: np.ndarray, y:np.ndarray) -> Tuple[float, float]:
        y_pred = self.w * X + self.b
        error = y_pred - y
        N = len(X)
        dw = (2.0 / N) * np.sum(error * X)
        db = (2.0 / N) * np.sum(error)

        return dw, db

    def _get_batch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        start_idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        batch_indices = indices[start_idx:start_idx+self.batch_size]
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        return X_batch, y_batch

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, List]:
        self._initialize_parameters()
        self.optimizer.reset()

        self.loss_history = []
        self.w_history = []
        self.b_history = []

        val_loss_history = []

        for epoch in range(self.epochs):
            indices = np.random.permutation(len(X))
            epoch_loss = 0.0

            for start_idx in range(0, len(X), self.batch_size):
                X_batch, y_batch = self._get_batch(X, y, indices, start_idx)

                dw, db = self._compute_gradients(X_batch, y_batch)

                self.w, self.b = self.optimizer.update(self.w, self.b, dw, db)

            loss = self._compute_loss(X, y)
            self.loss_history.append(loss)
            self.w_history.append(self.w)
            self.b_history.append(self.b)

            if X_val is not None and y_val is not None:
                val_loss = self._compute_loss(X_val, y_val)
                val_loss_history.append(val_loss)

            if self.verbose and (epoch + 1) % 10 == 0:
                val_msg = f"val_loss={val_loss_history[-1]:.6f}" if X_val is not None else ""
                print(f"Epoch {epoch+1}/{self.epochs}: loss={loss:.6f}{val_msg}")
                print(f"  w={self.w:.4f}, b={self.b:.4f}")

        history = {
            "loss": self.loss_history,
            "w": self.w_history,
            "b": self.b_history,
            "optimizer": str(self.optimizer)
        }

        if X_val is not None and y_val is not None:
            history["val_loss"] = val_loss_history

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None or self.b is None:
            raise ValueError("Model had not been trained yet!")

        return self.w * X + self.b

    def get_params(self) -> Tuple[float, float]:
        return self.w, self.b


def train_with_optimizer(
    optimizer_name: str,
    X: np.ndarray,
    y: np.ndarray,
    **kwargs
    ) -> Tuple[Dict[str, List], Trainer]:

    optimizer_kwargs = {k: v for k, v in kwargs.items() if k in ["learning_rate", "alpha", "rho", "beta1", "beta2", "epsilon"]}

    optimizer = get_optimizer(optimizer_name, **optimizer_kwargs)

    trainer_kwargs = {k: v for k, v in kwargs.items() if k in ["batch_size", "epochs", "verbose"]}

    trainer = Trainer(optimizer, **trainer_kwargs)

    history = trainer.train(X, y)

    return history, trainer

