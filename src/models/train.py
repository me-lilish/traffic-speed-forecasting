"""Learned models. All predict the speed CHANGE  y(t+h) - speed(t)  internally and return
absolute speed; this makes persistence the natural zero point of every model.

* RidgeForecaster  -- exact ridge regression solved from normal equations accumulated over
  ALL training windows in batches (no large design matrix in memory). Sensor id enters as
  a one-hot block whose Gram contributions are accumulated with bincount, so the one-hot
  matrix is never materialised. Alpha selected per horizon on validation MAE.
* HGBForecaster    -- sklearn HistGradientBoostingRegressor, one per horizon, trained on a
  reproducible random sample of training windows (seeded). Learning rate selected on val.
* GRUForecaster    -- optional torch (CPU) GRU over the 12-step (speed, flow, occupancy)
  sequence + sensor embedding; trained only if torch imports. Early stopping on val MAE.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np



# ============================================================================ Ridge
class RidgeForecaster:
    name = "ridge"

    def __init__(self, n_sensors: int, horizons, alpha_grid=(0.1, 1.0, 10.0, 100.0)):
        self.N = n_sensors
        self.horizons = list(horizons)
        self.alpha_grid = list(alpha_grid)
        self.mu = self.sd = None
        self.coef_ = None      # (D, H) dense-feature weights
        self.intercept_ = None  # (H,)
        self.sensor_w_ = None   # (N, H) one-hot sensor weights
        self.alpha_ = None      # (H,) selected alphas

    # -- normal-equation accumulation ------------------------------------------------
    def _init_stats(self, D):
        H = len(self.horizons)
        self._Gdd = np.zeros((D, D))
        self._Gsd = np.zeros((self.N, D))
        self._sd_ = np.zeros(D)       # sum of features
        self._cnt = np.zeros(self.N)  # per-sensor counts
        self._n = 0
        self._bd = np.zeros((D, H))
        self._bs = np.zeros((self.N, H))
        self._b1 = np.zeros(H)

    def set_scaling(self, X_sample: np.ndarray):
        self.mu = X_sample.mean(0).astype(np.float64)
        self.sd = X_sample.std(0).astype(np.float64) + 1e-6

    def partial_fit(self, X: np.ndarray, s: np.ndarray, delta: np.ndarray):
        Z = (X.astype(np.float64) - self.mu) / self.sd
        if not hasattr(self, "_Gdd"):
            self._init_stats(Z.shape[1])
        self._Gdd += Z.T @ Z
        np.add.at(self._Gsd, s, Z)
        self._sd_ += Z.sum(0)
        self._cnt += np.bincount(s, minlength=self.N)
        self._n += len(Z)
        dd = delta.astype(np.float64)
        self._bd += Z.T @ dd
        np.add.at(self._bs, s, dd)
        self._b1 += dd.sum(0)

    def _assemble(self):
        D = self._Gdd.shape[0]
        P = D + 1 + self.N
        G = np.zeros((P, P))
        G[:D, :D] = self._Gdd
        G[:D, D] = G[D, :D] = self._sd_
        G[D, D] = self._n
        G[:D, D + 1:] = self._Gsd.T
        G[D + 1:, :D] = self._Gsd
        G[D, D + 1:] = G[D + 1:, D] = self._cnt
        G[D + 1:, D + 1:] = np.diag(self._cnt)
        b = np.vstack([self._bd, self._b1[None, :], self._bs])
        return G, b, D

    def solve(self, alpha: float):
        G, b, D = self._assemble()
        reg = np.full(G.shape[0], alpha)
        reg[D] = 0.0  # intercept unpenalised
        W = np.linalg.solve(G + np.diag(reg), b)
        return W[:D], W[D], W[D + 1:]

    def _predict_with(self, W, X, s, last):
        wd, w1, ws = W
        Z = (X.astype(np.float64) - self.mu) / self.sd
        return (Z @ wd + w1 + ws[s] + last[:, None]).astype(np.float32)

    def select_alpha(self, Xv, sv, lastv, yv, mv):
        """Pick alpha per horizon on validation MAE. Returns {alpha: [MAE per horizon]}."""
        scores = {}
        sols = {}
        for a in self.alpha_grid:
            W = self.solve(a)
            sols[a] = W
            p = self._predict_with(W, Xv, sv, lastv)
            scores[a] = [float(np.mean(np.abs(p[mv[:, j], j] - yv[mv[:, j], j])))
                         for j in range(len(self.horizons))]
        H = len(self.horizons)
        self.alpha_ = [min(self.alpha_grid, key=lambda a: scores[a][j]) for j in range(H)]
        D = self._Gdd.shape[0]
        self.coef_ = np.zeros((D, H))
        self.intercept_ = np.zeros(H)
        self.sensor_w_ = np.zeros((self.N, H))
        for j, a in enumerate(self.alpha_):
            wd, w1, ws = sols[a]
            self.coef_[:, j], self.intercept_[j], self.sensor_w_[:, j] = wd[:, j], w1[j], ws[:, j]
        return scores

    def predict(self, X, s, last):
        return self._predict_with((self.coef_, self.intercept_, self.sensor_w_), X, s, last)

    def strip(self):
        for k in ("_Gdd", "_Gsd", "_sd_", "_cnt", "_bd", "_bs", "_b1"):
            if hasattr(self, k):
                delattr(self, k)
        return self


# ============================================================================ HGB
class HGBForecaster:
    name = "hgb"

    def __init__(self, horizons, max_iter=300, lr_grid=(0.05, 0.1), max_leaf_nodes=63,
                 early_stopping_rounds=20, seed=42):
        self.horizons = list(horizons)
        self.max_iter = max_iter
        self.lr_grid = list(lr_grid)
        self.max_leaf_nodes = max_leaf_nodes
        self.esr = early_stopping_rounds
        self.seed = seed
        self.models_ = {}
        self.selection_ = {}

    def fit_select(self, Xtr, last_tr, ytr, mtr, Xv, last_v, yv, mv, log=print):
        from sklearn.ensemble import HistGradientBoostingRegressor

        for j, h in enumerate(self.horizons):
            m = mtr[:, j]
            best = None
            self.selection_[h] = {}
            for lr in self.lr_grid:
                t0 = time.time()
                mdl = HistGradientBoostingRegressor(
                    loss="squared_error", learning_rate=lr, max_iter=self.max_iter,
                    max_leaf_nodes=self.max_leaf_nodes, min_samples_leaf=50,
                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=self.esr, random_state=self.seed,
                )
                mdl.fit(Xtr[m], ytr[m, j] - last_tr[m])
                pv = mdl.predict(Xv) + last_v
                mae = float(np.mean(np.abs(pv[mv[:, j]] - yv[mv[:, j], j])))
                self.selection_[h][lr] = {"val_MAE": mae, "n_iter": int(mdl.n_iter_),
                                          "seconds": round(time.time() - t0, 1)}
                log(f"    hgb h={h} lr={lr}: val MAE={mae:.4f} iters={mdl.n_iter_} "
                    f"({time.time() - t0:.0f}s)")
                if best is None or mae < best[0]:
                    best = (mae, mdl)
            self.models_[h] = best[1]
        return self.selection_

    def predict(self, X, last):
        return np.stack([self.models_[h].predict(X) + last for h in self.horizons],
                        axis=1).astype(np.float32)


# ============================================================================ GRU
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def build_gru_module(n_sensors, n_channels, n_static, n_out, hidden=64, layers=1, embed=16):
    import torch
    from torch import nn

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_sensors, embed)
            self.gru = nn.GRU(n_channels, hidden, num_layers=layers, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(hidden + embed + n_static, hidden), nn.ReLU(),
                nn.Linear(hidden, n_out),
            )

        def forward(self, seq, sid, static):
            _, h = self.gru(seq)
            z = torch.cat([h[-1], self.emb(sid), static], dim=1)
            return self.head(z)

    return GRUNet()


class GRUForecaster:
    """Sequence model. Static inputs: daily/weekly phase sin/cos (same as tabular)."""

    name = "gru"

    def __init__(self, n_sensors, horizons, speed_std, hidden=64, layers=1, embed_dim=16,
                 seed=42):
        self.N = n_sensors
        self.horizons = list(horizons)
        self.speed_std = float(speed_std)
        self.hp = dict(hidden=hidden, layers=layers, embed=embed_dim)
        self.seed = seed
        self.net = None
        self.history_ = []

    @staticmethod
    def static_feats(t):
        from src.features.build_features import STEPS_PER_DAY, STEPS_PER_WEEK

        d = 2 * np.pi * (t % STEPS_PER_DAY) / STEPS_PER_DAY
        w = 2 * np.pi * (t % STEPS_PER_WEEK) / STEPS_PER_WEEK
        return np.stack([np.sin(d), np.cos(d), np.sin(w), np.cos(w)], 1).astype(np.float32)

    def _batch(self, fb, t, s):
        import torch

        seq = torch.from_numpy(np.ascontiguousarray(fb.sequence(t, s)))
        sid = torch.from_numpy(np.asarray(s, dtype=np.int64))
        st = torch.from_numpy(self.static_feats(np.asarray(t)))
        return seq, sid, st

    def predict(self, fb, t, s, batch=8192):
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(t), batch):
                tb, sb = t[i:i + batch], s[i:i + batch]
                d = self.net(*self._batch(fb, tb, sb)).numpy() * self.speed_std
                out.append(d + fb.last_speed(tb, sb)[:, None])
        return np.concatenate(out).astype(np.float32)

    def fit(self, fb, x_clean, valid, t_tr, s_tr, t_v, s_v, yv, mv, epochs=12,
            batch_size=1024, lr=2e-3, patience=3, samples_per_epoch=600_000,
            max_threads=8, log=print):
        import torch

        from src.features.build_features import targets

        torch.set_num_threads(max_threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        H = len(self.horizons)
        self.net = build_gru_module(self.N, fb.xs.shape[-1], 4, H, **self.hp)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        best = (np.inf, None, -1)
        bad = 0
        n_tr = len(t_tr)
        for ep in range(epochs):
            t0 = time.time()
            self.net.train()
            idx = rng.choice(n_tr, size=min(samples_per_epoch, n_tr), replace=False)
            tot = 0.0
            for i in range(0, len(idx), batch_size):
                bi = idx[i:i + batch_size]
                tb, sb = t_tr[bi], s_tr[bi]
                y, m = targets(x_clean, valid, tb, sb, self.horizons)
                d = (y - fb.last_speed(tb, sb)[:, None]) / self.speed_std
                d_t = torch.from_numpy(d)
                m_t = torch.from_numpy(m.astype(np.float32))
                pred = self.net(*self._batch(fb, tb, sb))
                loss = (torch.abs(pred - d_t) * m_t).sum() / m_t.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += float(loss) * len(bi)
            pv = self.predict(fb, t_v, s_v)
            vmae = float(np.mean([np.mean(np.abs(pv[mv[:, j], j] - yv[mv[:, j], j]))
                                  for j in range(H)]))
            self.history_.append({"epoch": ep + 1, "train_L1_scaled": tot / len(idx),
                                  "val_MAE_mean_h": vmae, "seconds": round(time.time() - t0, 1)})
            log(f"    gru epoch {ep + 1}: train L1(scaled)={tot / len(idx):.4f} "
                f"val MAE(mean over h)={vmae:.4f} ({time.time() - t0:.0f}s)")
            if vmae < best[0] - 1e-4:
                best = (vmae, {k: v.clone() for k, v in self.net.state_dict().items()}, ep + 1)
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    log("    gru early stop")
                    break
        self.net.load_state_dict(best[1])
        self.best_epoch_ = best[2]
        return self.history_

    def save(self, path: Path):
        import torch

        torch.save({"state": self.net.state_dict(), "N": self.N, "horizons": self.horizons,
                    "speed_std": self.speed_std, "hp": self.hp, "seed": self.seed,
                    "history": self.history_}, path)

    @classmethod
    def load(cls, path: Path, n_channels=3):
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ck["N"], ck["horizons"], ck["speed_std"], hidden=ck["hp"]["hidden"],
                  layers=ck["hp"]["layers"], embed_dim=ck["hp"]["embed"], seed=ck["seed"])
        obj.net = build_gru_module(ck["N"], n_channels, 4, len(ck["horizons"]), **ck["hp"])
        obj.net.load_state_dict(ck["state"])
        obj.history_ = ck["history"]
        return obj


# ============================================================================ io
def save_sklearn(obj, path: Path):
    joblib.dump(obj, path, compress=3)


def load_sklearn(path: Path):
    return joblib.load(path)
