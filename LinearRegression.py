import numpy as np
from typing import Optional
from utils import train_val_split

def mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    y_true = y_true.reshape(y_pred.shape)
    n, m = y_true.shape
    return float(np.sum((y_pred - y_true) ** 2) / (n * m))

class LinearRegression:
    def __init__(self, random_state: Optional[int] = 42):
        self.random_state = random_state
        self.W = None
        self.b = None
        self.history_epoch = {"train": [], "val": []}
        self.history_steps = {"train": [], "val": []}

    def _init_params(self, d: int, m: int):
        rng = np.random.default_rng(self.random_state)
        self.W = rng.normal(0, 0.01, size=(d, m))
        self.b = np.zeros((1, m), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise ValueError("Model not fitted.")
        return np.asarray(X, dtype=float) @ self.W + self.b

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        y_true = np.asarray(y, dtype=float)
        if y_true.ndim == 1:
            y_true = y_true[:, None]
        return mse(y_pred, y_true)

    def save(self, path: str):
        if self.W is None:
            raise ValueError("Nothing to save")
        np.savez_compressed(path, W=self.W, b=self.b)

    def load(self, path: str):
        data = np.load(path, allow_pickle=False)
        self.W = data['W']
        self.b = data['b']

    def fit(self, X: np.ndarray, y: np.ndarray,
            batch_size: int = 32, regularization: float = 0.0,
            max_epochs: int = 100, patience: int = 3, learning_rate: float = 0.05,
            shuffle: bool = True, val_ratio: float = 0.1):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]

        X_tr, y_tr, X_val, y_val = train_val_split(X, y, val_ratio=val_ratio, random_state=self.random_state)
        n, d = X_tr.shape
        m = y_tr.shape[1]
        self._init_params(d, m)
        rng = np.random.default_rng(self.random_state)

        self.history_epoch = {"train": [], "val": []}
        self.history_steps = {"train": [], "val": []}

        best_val = np.inf
        best_W, best_b = None, None
        steps_no_improve = 0

        for epoch in range(max_epochs):
            idx = np.arange(n)
            if shuffle: rng.shuffle(idx)
            Xs, ys = X_tr[idx], y_tr[idx]

            epoch_train_losses = []
            epoch_val_losses = []

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                Xb, yb = Xs[start:end], ys[start:end]

                y_pred = Xb @ self.W + self.b
                n_b, m_b = yb.shape
                mse_loss = np.sum((y_pred - yb)**2) / (n_b*m_b)
                l2 = regularization * np.sum(self.W**2)
                train_loss = mse_loss + l2

                resid = (y_pred - yb)
                grad_W = (2.0/(n_b*m_b)) * (Xb.T @ resid) + 2.0*regularization*self.W
                grad_b = (2.0/(n_b*m_b)) * np.sum(resid, axis=0, keepdims=True)

                self.W -= learning_rate * grad_W
                self.b -= learning_rate * grad_b

                val_pred = X_val @ self.W + self.b
                val_loss = mse(val_pred, y_val) + regularization*np.sum(self.W**2)

                self.history_steps["train"].append(float(train_loss))
                self.history_steps["val"].append(float(val_loss))
                epoch_train_losses.append(train_loss)
                epoch_val_losses.append(val_loss)

                if val_loss < best_val - 1e-12:
                    best_val = val_loss
                    best_W, best_b = self.W.copy(), self.b.copy()
                    steps_no_improve = 0
                else:
                    steps_no_improve += 1
                    if steps_no_improve >= patience:
                        if best_W is not None:
                            self.W, self.b = best_W, best_b
                        if epoch_train_losses:
                            self.history_epoch["train"].append(float(np.mean(epoch_train_losses)))
                            self.history_epoch["val"].append(float(np.mean(epoch_val_losses)))
                        return self

            if epoch_train_losses:
                self.history_epoch["train"].append(float(np.mean(epoch_train_losses)))
                self.history_epoch["val"].append(float(np.mean(epoch_val_losses)))

        if best_W is not None:
            self.W, self.b = best_W, best_b
        return self
