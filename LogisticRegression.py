import numpy as np
from typing import Optional
from utils import train_val_split

class LogisticRegression:
    def __init__(self, random_state: Optional[int] = 42):
        self.random_state = random_state
        self.W = None
        self.b = None
        self.history = {"train": [], "val": []}
        self.classes_ = None

    def _init_params(self, d: int, k: int):
        rng = np.random.default_rng(self.random_state)
        self.W = rng.normal(0, 0.01, size=(d, k))
        self.b = np.zeros((1, k), dtype=float)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        logits = X @ self.W + self.b
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def save(self, path: str):
        if self.W is None:
            raise ValueError("Nothing to save")
        np.savez_compressed(path, W=self.W, b=self.b, classes=self.classes_)

    def load(self, path: str):
        data = np.load(path, allow_pickle=False)
        self.W = data["W"]; self.b = data["b"]
        self.classes_ = data["classes"] if "classes" in data.files else None

    def fit(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32, max_epochs: int = 300, patience: int = 10,
            learning_rate: float = 0.1, l2: float = 0.01, shuffle: bool = True, val_ratio: float = 0.1):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).ravel()
        self.classes_ = np.unique(y)

        X_tr, y_tr, X_val, y_val = train_val_split(X, y, val_ratio=val_ratio, random_state=self.random_state)
        n, d = X_tr.shape
        k = int(np.max(y)) + 1
        self._init_params(d, k)
        rng = np.random.default_rng(self.random_state)

        best_val = np.inf
        best_W, best_b = None, None
        no_improve = 0
        self.history = {"train": [], "val": []}

        for _ in range(max_epochs):
            idx = np.arange(n)
            if shuffle: rng.shuffle(idx)
            Xs, ys = X_tr[idx], y_tr[idx]
            batch_losses = []

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                Xb, yb = Xs[start:end], ys[start:end]

                logits = Xb @ self.W + self.b
                P = self._softmax(logits)
                rows = np.arange(yb.shape[0])
                eps = 1e-12
                ce = -np.sum(np.log(P[rows, yb] + eps)) / yb.shape[0]
                loss = ce + l2*np.sum(self.W**2)
                batch_losses.append(loss)

                Y = np.zeros_like(P); Y[rows, yb] = 1.0
                grad_logits = (P - Y) / yb.shape[0]
                grad_W = Xb.T @ grad_logits + 2.0*l2*self.W
                grad_b = np.sum(grad_logits, axis=0, keepdims=True)

                self.W -= learning_rate * grad_W
                self.b -= learning_rate * grad_b

            val_logits = X_val @ self.W + self.b
            val_P = self._softmax(val_logits)
            rows = np.arange(y_val.shape[0])
            val_ce = -np.sum(np.log(val_P[rows, y_val] + 1e-12)) / y_val.shape[0]
            val_loss = val_ce + l2*np.sum(self.W**2)
            self.history["train"].append(float(np.mean(batch_losses)))
            self.history["val"].append(float(val_loss))

            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_W, best_b = self.W.copy(), self.b.copy()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_W is not None:
            self.W, self.b = best_W, best_b
        return self
