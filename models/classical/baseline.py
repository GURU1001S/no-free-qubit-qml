from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

class _MLP(nn.Module):

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

@dataclass
class MLPLog:
    losses: List[float] = field(default_factory=list)
    n_epochs: int = 0
    train_mse: float = float('inf')
    elapsed_seconds: float = 0.0

class MLPBaseline:

    def __init__(self, n_features: int, lr: float=0.001, max_epochs: int=300, batch_size: int=64, device: Optional[str]=None, seed: Optional[int]=None):
        self.n_features = n_features
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.seed = seed
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self._scaler = StandardScaler()
        self._model = _MLP(n_features).to(self.device)
        self._fitted = False
        self.log: Optional[MLPLog] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool=False) -> MLPLog:
        log = MLPLog()
        t0 = time.time()
        X_s = self._scaler.fit_transform(X_train)
        X_t = torch.tensor(X_s, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        n = len(X_t)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        self._model.train()
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.max_epochs):
            idx = torch.from_numpy(rng.choice(n, size=self.batch_size, replace=n < self.batch_size))
            X_b, y_b = (X_t[idx], y_t[idx])
            opt.zero_grad()
            y_pred = self._model(X_b)
            loss = nn.functional.mse_loss(y_pred, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            opt.step()
            sched.step()
            log.losses.append(float(loss.item()))
            if verbose and epoch % 50 == 0:
                print(f'  [MLP] epoch {epoch:4d} | mse={loss.item():.4e}')
        self._model.eval()
        with torch.no_grad():
            y_all = self._model(X_t)
            log.train_mse = float(nn.functional.mse_loss(y_all, y_t).item())
        log.n_epochs = self.max_epochs
        log.elapsed_seconds = time.time() - t0
        self._fitted = True
        self.log = log
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_s = self._scaler.transform(X)
        X_t = torch.tensor(X_s, dtype=torch.float32, device=self.device)
        self._model.eval()
        with torch.no_grad():
            y_pred = self._model(X_t).cpu().numpy()
        return y_pred.astype(np.float32)

    def model_card(self) -> Dict:
        n_params = sum((p.numel() for p in self._model.parameters()))
        return {'model': 'MLPBaseline', 'architecture': 'Linear(n,128) → ReLU → Linear(128,64) → ReLU → Linear(64,1)', 'n_params': n_params, 'optimizer': 'Adam + CosineAnnealingLR', 'lr': self.lr, 'max_epochs': self.max_epochs, 'device': self.device}

@dataclass
class GBTLog:
    train_mse: float = float('inf')
    elapsed_seconds: float = 0.0
    n_estimators: int = 0

class GBTBaseline:

    def __init__(self, n_estimators: int=200, max_depth: int=4, learning_rate: float=0.1, subsample: float=0.8, seed: Optional[int]=None):
        self.seed = seed
        self._scaler = StandardScaler()
        self._model = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, subsample=subsample, random_state=seed)
        self._fitted = False
        self.log: Optional[GBTLog] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, verbose: bool=False) -> GBTLog:
        log = GBTLog()
        t0 = time.time()
        X_s = self._scaler.fit_transform(X_train)
        self._model.fit(X_s, y_train)
        y_pred_train = self._model.predict(X_s)
        log.train_mse = float(np.mean((y_pred_train - y_train) ** 2))
        log.elapsed_seconds = time.time() - t0
        log.n_estimators = self._model.n_estimators_
        self._fitted = True
        self.log = log
        if verbose:
            print(f'  [GBT] train_mse={log.train_mse:.4e} | t={log.elapsed_seconds:.2f}s')
        return log

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError('Call .fit() before .predict()')
        X_s = self._scaler.transform(X)
        return self._model.predict(X_s).astype(np.float32)

    def model_card(self) -> Dict:
        return {'model': 'GBTBaseline', 'type': 'GradientBoostingRegressor (sklearn)', 'n_estimators': self._model.n_estimators, 'max_depth': self._model.max_depth, 'learning_rate': self._model.learning_rate, 'subsample': self._model.subsample}