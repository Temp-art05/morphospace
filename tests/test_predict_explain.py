"""SHAP gộp theo trục trên mô hình nhỏ + báo cáo Markdown/JSON."""

import json
from dataclasses import replace

import pytest
from test_predict_train import _tpl, store  # noqa: F401  (fixture dùng chung)

from morphospace.predict import explain, report, train
from morphospace.space.axes import AXES


def test_shap_grouped_by_axis(store):  # noqa: F811
    cfg, con, vdb, _ = store
    rep = train.train(cfg, con, vdb, backend="sklearn")
    shap = rep.metrics["shap"]
    groups = shap["groups"]
    assert {f"axis:{a.name}" for a in AXES} | {"embedding", "genre", "network", "geo"} == set(groups)
    assert sum(g["share"] for g in groups.values()) == pytest.approx(1.0)
    axes = {k: v for k, v in groups.items() if k.startswith("axis:")}
    assert max(axes, key=lambda k: axes[k]["mean_abs"]) == "axis:color"
    assert axes["axis:color"]["direction"] == "+"


def test_shap_function_on_fitted_ranker(store):  # noqa: F811
    cfg, con, vdb, _ = store
    from morphospace.predict import features as F
    from morphospace.predict.rank import make_ranker

    df = F.load_frame(con, vdb, cfg)
    pipe = F.FeaturePipeline(pca_dim=4, seed=0).fit(df)
    fs = pipe.transform(df)
    r = make_ranker("sklearn", {"n_estimators": 30})
    r.fit(fs.X, fs.y, [len(fs.y)], categorical=fs.categorical, seed=0)
    out = explain.shap_by_group(r, fs, max_n=100, seed=0)
    assert out["n"] == 100 and set(out["groups"]) == set(fs.groups)


def test_report_md_json(store):  # noqa: F811
    cfg, con, vdb, _ = store
    rep = train.train(replace(cfg, predict=replace(cfg.predict, ks=(5,))), con, vdb, backend="sklearn")
    md, js = report.write(cfg, con)
    assert md.name == f"predict-{rep.run_id}.md" and md.parent == cfg.data_dir / "reports"
    data = json.loads(js.read_text())
    assert {"run_id", "ndcg", "ci", "baseline", "lift", "shap_axes", "warnings"} <= set(data)
    assert data["ci"]["5"]["lo"] <= data["ndcg"]["5"] <= data["ci"]["5"]["hi"]
    text = md.read_text()
    assert "NDCG@5" in text and "A/B" in text and "nhân quả" in text
    with pytest.raises(train.NoModel):
        report.write(cfg, con, run_id="pr-none")
