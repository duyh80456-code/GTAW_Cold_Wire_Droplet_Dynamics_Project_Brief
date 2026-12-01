"""Gaussian-process regime classifier (following White et al. [1]).

ARD squared-exponential kernel on standardised window statistics plus (I, H, vw); hyper-parameters
by marginal likelihood. Note: scikit-learn implements the Laplace approximation per class
(one-vs-rest), not the joint multi-class Laplace of Rasmussen & Williams Alg. 3.3; with few
classes and calibrated OvR probabilities this is the usual practical substitute.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["f_transfer_hz", "interval_cv", "area_mean", "area_p95", "area_at_transfer",
            "osc_amp", "bridge_frac", "neck_ratio", "plume_level", "dA_dt", "gap_trend",
            "spatter_frac", "bond", "weber", "size_ratio"]
CONTROLS = ["current_A", "wire_height_mm", "wire_feed_mm_s"]


class RegimeGP:
    def __init__(self, features: Sequence[str] = None, uncertain_below: float = 0.6,
                 n_restarts: int = 2, seed: int = 0):
        self.features = list(features) if features else None
        self.uncertain_below = uncertain_below
        self.n_restarts, self.seed = n_restarts, seed

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features_].to_numpy(float)

    def fit(self, df: pd.DataFrame, y: Sequence[str]) -> "RegimeGP":
        cand = self.features or [c for c in FEATURES + CONTROLS if c in df]
        # drop columns that are entirely missing or constant (uninformative for ARD)
        self.features_: List[str] = [c for c in cand if df[c].notna().any() and df[c].nunique() > 1]
        d = len(self.features_)
        kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3))
        self.model_ = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            GaussianProcessClassifier(kernel=kernel, multi_class="one_vs_rest",
                                      n_restarts_optimizer=self.n_restarts, random_state=self.seed))
        self.model_.fit(self._X(df), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.model_.predict_proba(self._X(df))
        return pd.DataFrame(p, columns=self.classes_, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_proba(df)
        out = pd.DataFrame({"regime_pred": p.idxmax(1), "p_max": p.max(1)})
        out["uncertain"] = out["p_max"] < self.uncertain_below
        return pd.concat([out, p.add_prefix("p_")], axis=1)

    def length_scales(self) -> pd.Series:
        """ARD length scales (small = relevant feature). For OvR: mean over the binary GPs."""
        gpc = self.model_[-1]
        ests = getattr(gpc.base_estimator_, "estimators_", None) or [gpc.base_estimator_]
        ls = np.mean([e.kernel_.k2.length_scale for e in ests], 0)
        return pd.Series(np.atleast_1d(ls), index=self.features_).sort_values()


def regime_map(windows: pd.DataFrame, pred: pd.DataFrame, by: Sequence[str] = CONTROLS) -> pd.DataFrame:
    """Mean predicted class probability per measured operating condition."""
    cols = [c for c in pred if c.startswith("p_") and c != "p_max"]
    df = pd.concat([windows[list(by)], pred[cols]], axis=1)
    m = df.groupby(list(by)).mean()
    m["regime"] = m.idxmax(1).str[2:]
    return m
