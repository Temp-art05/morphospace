"""Mô hình xếp hạng sau một giao diện: LightGBM lambdarank (chính), CatBoost YetiRank (extra),
sklearn pointwise.

Thư viện import lười. Không nạp được (thiếu gói, hoặc wheel LightGBM thiếu `libomp` trên macOS ⇒ `OSError`) ⇒
`RankerUnavailable` kèm gợi ý cài; KHÔNG tự rơi sang backend khác (chọn rõ bằng `--backend`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np

HINTS = {
    "lightgbm": "brew install libomp (macOS) rồi `uv sync`; hoặc chạy với `--backend sklearn`",
    "catboost": "uv sync --extra predict",
    "sklearn": "uv sync",
}
NUM_THREADS = 2


class RankerUnavailable(RuntimeError):
    def __init__(self, backend: str, err: BaseException | str):
        self.backend = backend
        self.hint = HINTS.get(backend, "")
        super().__init__(f"không nạp được backend `{backend}`: {err}. Gợi ý: {self.hint}")


class Ranker(Protocol):
    name: str
    version: str

    def fit(self, X, y, group_sizes, *, categorical: list[int], seed: int) -> None: ...
    def predict(self, X) -> np.ndarray: ...
    def contributions(self, X) -> np.ndarray: ...  # SHAP [n, n_features]
    def save(self, d: Path) -> None: ...


def _import_lightgbm():
    import lightgbm

    return lightgbm


def _import_catboost():
    import catboost

    return catboost


def time_split(weeks: Iterable[date], test_frac: float) -> tuple[list[date], list[date]]:
    """Chia theo thời gian: `test_frac` số tuần CUỐI làm test (≥ 1 tuần mỗi bên)."""
    uniq = sorted(set(weeks))
    if len(uniq) < 2:
        raise ValueError(
            f"cần ít nhất 2 tuần có nhãn để chia train/test theo thời gian (đang có {len(uniq)})"
        )
    n_test = min(len(uniq) - 1, max(1, round(len(uniq) * test_frac)))
    return uniq[:-n_test], uniq[-n_test:]


class LightGBMRanker:
    name = "lightgbm"

    def __init__(self, params: dict | None = None):
        self.lgb = _import_lightgbm()
        self.version = self.lgb.__version__
        self.params = params or {}
        self.booster = None

    def fit(self, X, y, group_sizes, *, categorical, seed):
        p = self.params
        model = self.lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=p.get("n_estimators", 200),
            num_leaves=p.get("num_leaves", 15),
            learning_rate=p.get("learning_rate", 0.05),
            min_child_samples=p.get("min_child_samples", 5),
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            num_threads=NUM_THREADS,
            verbose=-1,
        )
        model.fit(X, y, group=list(group_sizes), categorical_feature=list(categorical))
        self.booster = model.booster_

    def predict(self, X):
        return np.asarray(self.booster.predict(X, num_threads=NUM_THREADS), dtype=float)

    def contributions(self, X):
        try:
            import shap

            return np.asarray(shap.TreeExplainer(self.booster).shap_values(X), dtype=float)
        except Exception:  # bản shap không hợp phiên bản LightGBM ⇒ TreeSHAP gốc của LightGBM
            return np.asarray(self.booster.predict(X, pred_contrib=True), dtype=float)[:, :-1]

    def save(self, d: Path):
        self.booster.save_model(str(d / "model.txt"))

    @classmethod
    def load(cls, d: Path, params: dict | None = None) -> LightGBMRanker:
        r = cls(params)
        r.booster = r.lgb.Booster(model_file=str(d / "model.txt"))
        return r


class CatBoostRanker:
    name = "catboost"

    def __init__(self, params: dict | None = None):
        self.cb = _import_catboost()
        self.version = self.cb.__version__
        self.params = params or {}
        self.model = None

    def fit(self, X, y, group_sizes, *, categorical, seed):
        p = self.params
        gid = np.repeat(np.arange(len(group_sizes)), list(group_sizes))
        self.model = self.cb.CatBoostRanker(
            loss_function="YetiRank",
            iterations=p.get("n_estimators", 200),
            learning_rate=p.get("learning_rate", 0.05),
            depth=6,
            random_seed=seed,
            thread_count=NUM_THREADS,
            verbose=False,
            allow_writing_files=False,
        )
        self.model.fit(X, y, group_id=gid)

    def predict(self, X):
        return np.asarray(self.model.predict(X), dtype=float)

    def contributions(self, X):
        pool = self.cb.Pool(X)
        return np.asarray(self.model.get_feature_importance(pool, type="ShapValues"), dtype=float)[:, :-1]

    def save(self, d: Path):
        self.model.save_model(str(d / "model.cbm"))

    @classmethod
    def load(cls, d: Path, params: dict | None = None) -> CatBoostRanker:
        r = cls(params)
        r.model = r.cb.CatBoostRanker()
        r.model.load_model(str(d / "model.cbm"))
        return r


class SklearnRanker:
    """Dự phòng pointwise: HistGradientBoostingRegressor học bậc liên quan. Chỉ khi chọn rõ
    `--backend sklearn`.

    Mã danh mục (dòng app, network) được coi là số thứ tự, không khai `categorical_features`:
    TreeSHAP của `shap`
    không đọc đúng nhánh chia theo tập danh mục của HGB (giải thích sai lệch).
    """

    name = "sklearn"

    def __init__(self, params: dict | None = None):
        import sklearn

        self.version = sklearn.__version__
        self.params = params or {}
        self.model = None

    def fit(self, X, y, group_sizes, *, categorical, seed):
        from sklearn.ensemble import HistGradientBoostingRegressor

        p = self.params
        self.model = HistGradientBoostingRegressor(
            max_iter=p.get("n_estimators", 200),
            learning_rate=p.get("learning_rate", 0.05),
            max_leaf_nodes=max(2, p.get("num_leaves", 15)),
            min_samples_leaf=p.get("min_child_samples", 5),
            categorical_features=None,
            random_state=seed,
        )
        # cột toàn NaN (vd kho chưa có trục) làm bước chia bin của HGB lỗi ⇒ thay hằng 0 khi fit (không tách
        # được); lúc predict NaN vẫn đi nhánh thiếu như cũ
        X = np.asarray(X, dtype=float)
        dead = np.isnan(X).all(axis=0)
        if dead.any():
            X = X.copy()
            X[:, dead] = 0.0
        self.model.fit(X, y)

    def predict(self, X):
        return np.asarray(self.model.predict(X), dtype=float)

    def contributions(self, X):
        import shap

        try:
            return np.asarray(shap.TreeExplainer(self.model).shap_values(X), dtype=float)
        except Exception:  # TreeExplainer không hỗ trợ ⇒ permutation trên mẫu nhỏ
            n = min(len(X), 200)
            Xs = X[:n]
            bg = np.nan_to_num(Xs[: min(50, n)], nan=0.0)
            ex = shap.explainers.Permutation(self.model.predict, bg, seed=0)
            return np.asarray(ex(Xs).values, dtype=float)

    def save(self, d: Path):
        import joblib

        joblib.dump(self.model, d / "model.joblib")

    @classmethod
    def load(cls, d: Path, params: dict | None = None) -> SklearnRanker:
        import joblib

        r = cls(params)
        r.model = joblib.load(d / "model.joblib")
        return r


BACKENDS = {"lightgbm": LightGBMRanker, "catboost": CatBoostRanker, "sklearn": SklearnRanker}


def _resolve(name: str):
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(f"backend lạ `{name}` (chọn: {', '.join(BACKENDS)})")
    return cls


def make_ranker(name: str, params: dict | None = None) -> Ranker:
    cls = _resolve(name)
    try:
        return cls(params)
    except (ImportError, OSError) as e:
        raise RankerUnavailable(name, e) from None


def load_ranker(name: str, d: Path) -> Ranker:
    cls = _resolve(name)
    meta = d / "meta.json"
    params = json.loads(meta.read_text()).get("hyper", {}) if meta.exists() else {}
    try:
        return cls.load(d, params)
    except (ImportError, OSError) as e:
        if isinstance(e, FileNotFoundError):
            raise
        raise RankerUnavailable(name, e) from None
