"""Dựng không gian (`build`) và thêm điểm mới (`add`): trục → ma trận → chiếu → cụm → mật độ → ghi kho.

Artifact: `data/space/<space_id>/` (reducer.joblib, projector.*, fit_matrix.npy, fit_meta.npz, ids.json,
meta.json).
`space_model.artifact_dir` lưu đường dẫn TƯƠNG ĐỐI `data_dir` để chép kho sang máy khác vẫn dùng được.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from morphospace import domains
from morphospace.disk import ensure_free
from morphospace.domains import axes_engine
from morphospace.space import clustering, density, projection


class NoVectors(RuntimeError):
    """Chưa có embedding nào cho không gian cấu hình."""


class NoSpace(RuntimeError):
    """Chưa build không gian nào."""


@dataclass
class BuildReport:
    space_id: str
    method: str
    n: int
    n_clusters: int
    noise_share: float
    n_missing_vec: int
    embed_model: str


@dataclass
class AddReport:
    space_id: str
    n_added: int
    n_missing_vec: int = 0
    n_other_version: int = 0


def _snapshot(ids: list[str], embed_version: str, axes_version: str) -> str:
    h = hashlib.sha256()
    for part in [*sorted(ids), embed_version, axes_version]:
        h.update(part.encode())
        h.update(b"|")
    return h.hexdigest()


def artifact_path(cfg, rel: str) -> Path:
    return cfg.data_dir / rel


def build(
    cfg,
    con,
    vdb,
    *,
    method: str | None = None,
    seed: int | None = None,
    pca_dim: int | None = None,
    min_cluster_size: int | None = None,
    n_epochs: int | None = None,
) -> BuildReport:
    sc = cfg.space
    sc = replace(
        sc,
        **{
            k: v
            for k, v in {
                "method": method,
                "seed": seed,
                "pca_dim": pca_dim,
                "min_cluster_size": min_cluster_size,
            }.items()
            if v is not None
        },
    )
    dom = domains.current(cfg)
    axes_engine.compute_all(con, dom.axes, dom.tags)
    data = projection.load_matrix(sc, con, vdb, axes=dom.axes)
    if not data.ids:
        raise NoVectors(f"chưa có embedding `{sc.embed_space}` ({sc.segment}): chạy `ms perceive run` trước")
    n = len(data.ids)
    use_method = "pca" if n < 10 else sc.method
    reducer = projection.Reducer.fit(data.emb, sc.pca_dim, sc.seed)
    axis_weights = dom.axis_weights(cfg)
    weights = dom.axes.weight_vector(axis_weights)
    X = projection.combine(reducer.transform(data.emb), data.axes, weights, sc.axis_block_weight)
    proj = projection.make_projector(
        use_method, n_neighbors=sc.n_neighbors, min_dist=sc.min_dist, seed=sc.seed, n_epochs=n_epochs
    )
    xy = proj.fit(X)
    labels, core = clustering.cluster(X, sc.min_cluster_size)
    dens, kdist = density.knn_density(X, sc.knn_k)

    space_id = "sp-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    rel = f"space/{space_id}"
    d = artifact_path(cfg, rel)
    ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=X.nbytes * 4 + data.emb.nbytes)
    d.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(reducer, d / "reducer.joblib")
    proj.save(d)
    np.save(d / "fit_matrix.npy", X)
    np.savez(d / "fit_meta.npz", labels=labels, core=core, knn_dist=kdist, xy=xy)
    (d / "ids.json").write_text(json.dumps(data.ids))
    params = {
        "method": use_method,
        "embed_space": sc.embed_space,
        "segment": sc.segment,
        "pca_dim": sc.pca_dim,
        "pca_used": reducer.n_components,
        "n_neighbors": sc.n_neighbors,
        "min_dist": sc.min_dist,
        "seed": sc.seed,
        "min_cluster_size": sc.min_cluster_size,
        "knn_k": sc.knn_k,
        "axis_block_weight": sc.axis_block_weight,
        "axis_weights": dict(axis_weights),
        "axes_version": dom.axes.version,
        "embed_model": data.embed_model,
        "embed_model_version": data.embed_version,
    }
    (d / "meta.json").write_text(json.dumps(params, ensure_ascii=False))

    n_clusters = len(set(labels.tolist()) - {-1})
    noise = float((labels == -1).mean()) if n else 0.0
    metrics = {"n": n, "n_clusters": n_clusters, "noise_share": noise, "n_missing_vec": data.n_missing_vec}
    run_id = "run-" + uuid.uuid4().hex[:12]
    con.execute("BEGIN")
    try:
        con.execute(
            "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'space', ?, ?, ?)",
            [
                run_id,
                json.dumps(params, ensure_ascii=False),
                json.dumps(metrics),
                _snapshot(data.ids, data.embed_version, dom.axes.version),
            ],
        )
        con.execute("UPDATE space_model SET is_current = false WHERE embed_space = ?", [sc.embed_space])
        con.execute(
            "INSERT INTO space_model (id, model_run_id, method, embed_space, segment, embed_model, "
            "embed_model_version, axes_version, pca_dim, params, n_fit, artifact_dir, is_current) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, true)",
            [
                space_id,
                run_id,
                use_method,
                sc.embed_space,
                sc.segment,
                data.embed_model,
                data.embed_version,
                dom.axes.version,
                reducer.n_components,
                json.dumps(params, ensure_ascii=False),
                n,
                rel,
            ],
        )
        _write_points(con, space_id, data.ids, xy, labels, dens, kdist, is_fit=True)
        for cl in sorted(set(labels.tolist()) - {-1}):
            m = labels == cl
            summary = {"axes_mean": {a.name: _nanmean(data.axes[m, j]) for j, a in enumerate(dom.axes.axes)}}
            con.execute(
                "INSERT INTO space_cluster VALUES (?, ?, ?, ?, ?, ?)",
                [
                    space_id,
                    int(cl),
                    int(m.sum()),
                    float(xy[m, 0].mean()),
                    float(xy[m, 1].mean()),
                    json.dumps(summary),
                ],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        shutil.rmtree(d, ignore_errors=True)  # artifact đã ghi trước transaction: không để thư mục mồ côi
        raise
    return BuildReport(space_id, use_method, n, n_clusters, noise, data.n_missing_vec, data.embed_model)


def _nanmean(v: np.ndarray) -> float | None:
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else None


def _write_points(con, space_id, ids, xy, labels, dens, kdist, *, is_fit: bool) -> None:
    for i, cid in enumerate(ids):
        con.execute(
            "INSERT OR REPLACE INTO space_point "
            "(space_id, creative_id, x, y, cluster, density, knn_dist, is_fit) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                space_id,
                cid,
                float(xy[i, 0]),
                float(xy[i, 1]),
                int(labels[i]),
                float(dens[i]),
                float(kdist[i]),
                is_fit,
            ],
        )


def current_space(con, space_id: str | None = None) -> dict | None:
    sql = "SELECT * FROM space_model WHERE " + (
        "id = ?" if space_id else "is_current ORDER BY created_at DESC"
    )
    cur = con.execute(sql + " LIMIT 1", [space_id] if space_id else [])
    row = cur.fetchone()
    if row is None:
        return None
    return dict(zip([c[0] for c in cur.description], row, strict=True))


def add(cfg, con, vdb, space_id: str | None = None) -> AddReport:
    """Creative có vector nhưng chưa có điểm trong space hiện tại → transform bằng artifact đã lưu."""
    import joblib

    sm = current_space(con, space_id)
    if sm is None:
        raise NoSpace("chưa có không gian: chạy `ms space build` trước")
    params = json.loads(sm["params"])
    d = artifact_path(cfg, sm["artifact_dir"])
    have = {
        r[0]
        for r in con.execute("SELECT creative_id FROM space_point WHERE space_id = ?", [sm["id"]]).fetchall()
    }
    sc = replace(cfg.space, embed_space=sm["embed_space"], segment=sm["segment"])
    todo = [r[0] for r in con.execute("SELECT id FROM creative ORDER BY id").fetchall() if r[0] not in have]
    if not todo:
        return AddReport(sm["id"], 0)
    dom = domains.current(cfg)
    axes_engine.compute_all(con, dom.axes, dom.tags, todo, sm["axes_version"])
    data = projection.load_matrix(
        sc,
        con,
        vdb,
        only=todo,
        model=sm["embed_model"],
        model_version=sm["embed_model_version"],
        version=sm["axes_version"],
        axes=dom.axes,
    )
    if not data.ids:
        return AddReport(sm["id"], 0, data.n_missing_vec, data.n_other_version)
    reducer = joblib.load(d / "reducer.joblib")
    weights = dom.axes.weight_vector(params.get("axis_weights", {}))
    X = projection.combine(
        reducer.transform(data.emb), data.axes, weights, params.get("axis_block_weight", 1.0)
    )
    xy = projection.load_projector(d).transform(X)
    X_fit = np.load(d / "fit_matrix.npy")
    meta = np.load(d / "fit_meta.npz")
    labels = clustering.assign_to_fit(X_fit, meta["labels"], meta["core"], X)
    dens, kdist = density.density_against(X_fit, meta["knn_dist"], X, params.get("knn_k", cfg.space.knn_k))
    _write_points(con, sm["id"], data.ids, xy, labels, dens, kdist, is_fit=False)
    return AddReport(sm["id"], len(data.ids), data.n_missing_vec, data.n_other_version)


def report_dict(r) -> dict:
    return asdict(r)
