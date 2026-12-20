"""Train (chia theo thời gian) và chấm điểm creative; mọi lần đều ghi `model_run`.

Artifact: `data/models/predict/<run_id>/` (model, pipeline.joblib, meta.json);
`model_run.params.artifact_dir` lưu đường
dẫn TƯƠNG ĐỐI `data_dir`. Mô hình chấm điểm là mô hình fit trên tuần train (đúng mô hình đã được đánh giá).
Số liệu là quan sát: điểm chỉ để xếp ưu tiên, kết luận nhân quả phải qua A/B của nền tảng (D-5).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime

import pandas as pd

from morphospace import domains
from morphospace.disk import ensure_free
from morphospace.predict import evaluate as ev
from morphospace.predict import explain, rank, terrain
from morphospace.predict import features as F

MIN_TEST_GROUPS = 20


class NoLabels(RuntimeError):
    """Chưa có nhãn (chạy `ms label build`)."""


class NoModel(RuntimeError):
    """Chưa có mô hình dự báo (chạy `ms predict train`)."""


@dataclass
class TrainReport:
    run_id: str
    backend: str
    metrics: dict
    n_train_groups: int
    n_test_groups: int
    artifact_dir: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class ScoreReport:
    run_id: str
    n_scored: int
    n_unknown: int = 0  # creative được chỉ định nhưng không có embedding lẫn trục
    n_other_genre: int = 0  # bỏ vì ngoài dòng app của mô hình (`--genre` lúc train)
    terrain: terrain.TerrainReport | None = None


def _hyper(pc) -> dict:
    return {k: getattr(pc, k) for k in ("num_leaves", "n_estimators", "learning_rate", "min_child_samples")}


def _snapshot(*sets: F.FeatureSet) -> str:
    """Băm id+context+tuần+y của các tập (train rồi test, có nhãn phân tách)."""
    h = hashlib.sha256()
    for name, fs in zip(("train", "test"), sets, strict=False):
        h.update(f"#{name}\n".encode())
        for c, ctx, w, y in sorted(
            zip(fs.ids, fs.context, fs.week, fs.y.tolist(), strict=True), key=lambda t: t[:2]
        ):
            h.update(f"{c}|{ctx}|{w}|{y}\n".encode())
    return h.hexdigest()


def _group_sizes(context: list[str]) -> list[int]:
    sizes: list[int] = []
    prev = None
    for c in context:
        if c != prev:
            sizes.append(0)
            prev = c
        sizes[-1] += 1
    return sizes


def train(cfg, con, vdb, *, backend: str | None = None, genre_prefix: str | None = None,
          seed: int | None = None) -> TrainReport:  # fmt: skip
    pc = cfg.predict
    backend = backend or pc.backend
    seed = pc.seed if seed is None else seed
    hyper = _hyper(pc)
    ranker = rank.make_ranker(backend, hyper)  # backend hỏng ⇒ báo ngay, trước khi nạp dữ liệu
    dom = domains.current(cfg)
    rule_version = dom.rule_version(cfg)
    df = dom.load_train_frame(con, vdb, cfg, genre_prefix=genre_prefix)
    if df.empty:
        scope = f" cho dòng app `{genre_prefix}`" if genre_prefix else ""
        flag = "" if dom.name == domains.DEFAULT else f" --domain {dom.name}"
        raise NoLabels(f"chưa có nhãn{scope} (rule {rule_version}): chạy `ms label build{flag}` trước")
    tr_w, te_w = rank.time_split(df["week"], pc.test_frac)
    tr = df[df["week"].isin(tr_w)].sort_values(["context", "creative_id"]).reset_index(drop=True)
    te = df[df["week"].isin(te_w)].sort_values(["context", "creative_id"]).reset_index(drop=True)
    axis_names = None if dom.name == domains.DEFAULT else dom.axes.names  # ua_app: pipeline y như trước P9
    pipe = F.FeaturePipeline(pca_dim=pc.pca_dim, seed=seed, axis_names=axis_names).fit(tr)
    ftr, fte = pipe.transform(tr), pipe.transform(te)
    ranker.fit(ftr.X, ftr.y, _group_sizes(ftr.context), categorical=ftr.categorical, seed=seed)
    scores = ranker.predict(fte.X)
    metrics = ev.evaluate(scores, fte.context, fte.rank_pct, fte.team_rank, pc)
    metrics["shap"] = explain.shap_by_group(ranker, fte, seed=seed)
    metrics["n_groups_train"] = len(set(ftr.context))
    metrics["n_rows_train"] = len(ftr.y)
    metrics["n_missing_vec"] = int(ftr.n_missing_vec + fte.n_missing_vec)
    warnings = []
    if metrics["n_groups_test"] < MIN_TEST_GROUPS:
        warnings.append(
            f"chỉ {metrics['n_groups_test']} nhóm test (< {MIN_TEST_GROUPS}): khoảng tin cậy rộng"
        )
    if metrics["n_missing_vec"]:
        warnings.append(f"{metrics['n_missing_vec']} dòng thiếu embedding (chạy `ms perceive run`)")
    metrics["warnings"] = warnings

    run_id = "pr-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    rel = f"models/predict/{run_id}"
    d = cfg.data_dir / rel
    ensure_free(cfg.data_dir, cfg.min_free_gb, need_bytes=50_000_000)
    d.mkdir(parents=True, exist_ok=True)
    import joblib

    ranker.save(d)
    joblib.dump(pipe, d / "pipeline.joblib")
    params = {
        "backend": backend,
        "backend_version": ranker.version,
        "hyper": hyper,
        "seed": seed,
        "pca_dim": pc.pca_dim,
        "test_frac": pc.test_frac,
        "ks": list(pc.ks),
        "train_weeks": [str(w) for w in tr_w],
        "test_weeks": [str(w) for w in te_w],
        "feature_names": ftr.names,
        "rule_version": rule_version,
        "genre_prefix": genre_prefix,
        "artifact_dir": rel,
        "domain": dom.name,
    }
    (d / "meta.json").write_text(json.dumps({"run_id": run_id, **params}, indent=2))
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'predict', ?, ?, ?)",
        [run_id, json.dumps(params), json.dumps(metrics), _snapshot(ftr, fte)],
    )
    return TrainReport(
        run_id, backend, metrics, metrics["n_groups_train"], metrics["n_groups_test"], rel, warnings
    )


def get_run(con, run_id: str | None = None) -> tuple[str, dict, dict, str]:
    """(id, params, metrics, created_at) của lần train `run_id` hoặc mới nhất."""
    if run_id:
        r = con.execute(
            "SELECT id, params, metrics, created_at FROM model_run WHERE kind = 'predict' AND id = ?",
            [run_id],
        ).fetchone()
    else:
        r = con.execute(
            "SELECT id, params, metrics, created_at FROM model_run WHERE kind = 'predict' "
            "ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
    if r is None:
        raise NoModel(
            f"không có lần train `{run_id}`"
            if run_id
            else "chưa có mô hình dự báo: chạy `ms predict train` trước"
        )
    return r[0], json.loads(r[1]), json.loads(r[2]), str(r[3])


def score(cfg, con, vdb, *, run_id: str | None = None, creative_ids: list[str] | None = None) -> ScoreReport:
    """Chấm điểm creative (context '') bằng mô hình đã train; dựng địa hình nếu có không gian hiện hành."""
    import joblib

    run_id, params, _, _ = get_run(con, run_id)
    d = cfg.data_dir / params["artifact_dir"]
    if not (d / "pipeline.joblib").exists():
        raise NoModel(f"thiếu artifact của {run_id} ở {d}: train lại bằng `ms predict train`")
    ranker = rank.load_ranker(params["backend"], d)
    pipe: F.FeaturePipeline = joblib.load(d / "pipeline.joblib")
    df = domains.current(cfg).load_score_frame(con, vdb, cfg, creative_ids=creative_ids)
    n_unknown = 0
    if creative_ids is not None and not df.empty:
        # creative không có embedding lẫn trục: mọi đặc trưng trống ⇒ điểm vô nghĩa, không ghi
        ax_cols = [c for c in df.columns if c.startswith("axis_")]
        known = df["emb"].notna() | df[ax_cols].notna().any(axis=1)
        n_unknown = int((~known).sum())
        df = df[known].reset_index(drop=True)
    prefix = params.get("genre_prefix")
    n_other_genre = 0
    if prefix and not df.empty:
        # mô hình train cho một dòng app chỉ chấm creative của dòng đó (cùng luật lọc với `load_frame`)
        same = df["genre_path"].fillna("").str.startswith(prefix)
        n_other_genre = int((~same).sum())
        df = df[same].reset_index(drop=True)
    rep = ScoreReport(run_id, len(df), n_unknown=n_unknown, n_other_genre=n_other_genre)
    if not df.empty:
        fs = pipe.transform(df)
        s = ranker.predict(fs.X)
        out = pd.DataFrame(
            {"model_run_id": run_id, "creative_id": fs.ids, "context": "", "score": s.astype(float)}
        )
        con.register("_pred_rows", out)
        con.execute(
            "INSERT OR REPLACE INTO prediction (model_run_id, creative_id, context, score, created_at) "
            "SELECT model_run_id, creative_id, context, score, now() FROM _pred_rows"
        )
        con.unregister("_pred_rows")
    sp = con.execute(
        "SELECT id FROM space_model WHERE is_current ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if sp is not None:
        rep.terrain = terrain.build_terrain(
            con, run_id, sp[0], cfg.predict.terrain_grid, cfg.predict.terrain_bandwidth
        )
    snap = hashlib.sha256("\n".join(sorted(df["creative_id"])).encode() if not df.empty else b"").hexdigest()
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, "
        "'predict_score', ?, ?, ?)",
        [
            "ps-" + datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6],
            json.dumps({"predict_run": run_id, "creative_ids": creative_ids}),
            json.dumps({"n_scored": rep.n_scored, "terrain": asdict(rep.terrain) if rep.terrain else None}),
            snap,
        ],
    )
    return rep
