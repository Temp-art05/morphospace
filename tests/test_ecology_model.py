"""Mô hình phụ thuộc tần suất: khôi phục tham số cài sẵn, CI phủ giá trị thật, ARD, ghi model_run."""

import json

import numpy as np
import pytest
from ecology_fixture import cfg_mem, fitted, write

from morphospace.ecology import model

NAMES = ("a_own", "a_comp", "w_freq", "w_age", "sigma")


def test_recovers_parameters_on_base():
    m, ef = fitted("base", 0)
    for n in NAMES:
        assert ef.params[n] == pytest.approx(m.truth[n], rel=0.25), n
        lo, hi = ef.ci[n]
        assert lo <= ef.params[n] <= hi


def test_ci_coverage_over_seeds():
    """CI bootstrap cụm creative là CI CÓ ĐIỀU KIỆN trên thị trường (vị trí, lịch chạy, đối thủ) ⇒ giữ thị
    trường, chỉ rút lại nhiễu kết quả (ε, cú sốc, Poisson). Đo trên mô phỏng: phủ
    ~0,88–0,90 (danh nghĩa 0,95)."""
    hits = []
    for ns in range(8):
        m, ef = fitted("base", 0, n_boot=150, noise_seed=100 + ns)
        hits += [ef.ci[n][0] <= m.truth[n] <= ef.ci[n][1] for n in NAMES]
    assert np.mean(hits) >= 0.8


def test_simulation_has_outcome_noise():
    """Mô phỏng có ε_igt + cú sốc creative × tuần (không chỉ nhiễu Poisson); `noise_seed` giữ
    nguyên thị trường."""
    from ecology_fixture import sim

    a, b = sim("base", 0, noise_seed=1), sim("base", 0, noise_seed=2)
    assert a.units["eps"].std() == pytest.approx(np.hypot(0.2, 0.1), rel=0.15)
    assert (a.units["impressions"] == b.units["impressions"]).all()
    assert not np.allclose(a.units["eps"], b.units["eps"])


def test_no_competition_ci_covers_zero():
    _, ef = fitted("no_competition", 0)
    # H1 không được ủng hộ khi không có cạnh tranh thật
    assert ef.ci["a_comp"][0] <= 1e-9 and ef.p_one_sided("a_comp") > 0.05
    # có nhiễu ε ⇒ σ không xác định khi a = 0 (profile chọn σ nhỏ khớp nhiễu): a_own điểm có thể > 0 nhưng
    # khi đó mô hình phải tự cảnh báo, không im lặng
    assert ef.ci["a_own"][0] <= 0.02 or any("σ xác định kém" in w for w in ef.warnings)


def test_p_boot_recentered():
    assert model.p_boot([0.0, 0.0, 0.01, 0.02], 0.0) == 1.0  # θ̂ ở biên 0 ⇒ không bác bỏ
    assert model.p_boot(np.full(99, 0.5), 0.5) == pytest.approx(0.01)  # θ* − θ̂ = 0 < θ̂ mọi lần


def test_ard_recovers_sigma_ratio():
    m, ef = fitted("base", 3, n_boot=5, ard=True, sigma_axes=0.7, n_creatives=160)
    assert ef.names[-2:] == ["sigma_emb", "sigma_axes"]
    ratio = ef.params["sigma_axes"] / ef.params["sigma_emb"]
    assert ratio == pytest.approx(0.7 / 0.35, rel=0.15)
    # σ giữ cố định khi bootstrap ARD ⇒ không có CI cho σ (không in [điểm, điểm] như CI 95 %)
    assert ef.ci["sigma_emb"] == (None, None) and ef.ci["sigma_axes"] == (None, None)
    assert any("ARD" in w for w in ef.warnings)


def test_predict_and_components_add_up():
    _, ef = fitted("base", 0)
    c = ef.components()
    geo = np.array([ef.fe_geo[g] for g in c["geo"]])
    assert np.allclose(c["f"], c["r_hat"] + geo - c["own"] - c["comp"] - c["freq_term"] - c["age_term"])
    assert np.allclose(ef.predict(), c["f"])
    resid = c["y"] - c["f"]
    assert float(np.average(resid**2, weights=c["weight"])) < 0.05


def test_rhat_has_uncertainty():
    _, ef = fitted("base", 0)
    Z = ef.pos.Z[ef.pos.rows(ef.focal[:5])]
    mean, sd = ef.rhat(Z)
    assert mean.shape == (5,) and (sd > 0).all()


def test_run_persists_and_is_idempotent(ms_root, con, monkeypatch):
    monkeypatch.setenv("MS_ECOLOGY_N_BOOT", "8")
    monkeypatch.setenv("MS_ECOLOGY_SIGMA_GRID_N", "11")
    from morphospace import config

    cfg = config.load(ms_root.root)
    m, vdb, _ = write(cfg, con)
    rep = model.run(cfg, con, vdb)
    rows = con.execute(
        "SELECT name, value, lo, hi, truth FROM eco_param WHERE model_run_id = ?", [rep.run_id]
    ).fetchall()
    got = {r[0]: r for r in rows}
    assert set(got) == set(NAMES)
    assert got["sigma"][4] == 0.35 and got["a_own"][4] == 0.6
    assert got["sigma"][1] == pytest.approx(0.35, rel=0.15)
    kind, params, snap = con.execute(
        "SELECT kind, params, data_snapshot FROM model_run WHERE id = ?", [rep.run_id]
    ).fetchone()
    assert kind == "ecology_fit" and json.loads(params)["n_boot"] == 8 and snap == rep.snapshot
    n_unit = con.execute("SELECT count(*) FROM eco_unit WHERE model_run_id = ?", [rep.run_id]).fetchone()[0]
    assert n_unit == rep.n_units
    assert (
        con.execute("SELECT count(*) FROM eco_terrain WHERE model_run_id = ?", [rep.run_id]).fetchone()[0] > 0
    )
    assert con.execute("SELECT count(DISTINCT owner) FROM eco_density").fetchone()[0] == 2
    assert model.fit_path(cfg, rep.run_id).is_file()
    rep2 = model.run(cfg, con, vdb)
    assert rep2.run_id == rep.run_id and rep2.snapshot == rep.snapshot
    assert con.execute("SELECT count(*) FROM eco_unit").fetchone()[0] == n_unit
    assert con.execute("SELECT count(*) FROM model_run WHERE kind = 'ecology_fit'").fetchone()[0] == 1


def test_run_errors(ms_root, con):
    from morphospace.store import vectors

    with pytest.raises(model.NoData):
        model.run(ms_root, con, vectors.connect(ms_root.vectors_dir))


def test_load_fit_missing_file_is_nodata(tmp_path):
    from dataclasses import replace as dreplace

    cfg = dreplace(cfg_mem(), data_dir=tmp_path)
    with pytest.raises(model.NoData, match="ms ecology fit"):
        model.load_fit(cfg, "eco-fit-khong-co")


def test_own_density_warning_uses_estimated_sigma():
    """Cảnh báo "a_own khó tách khỏi FE" chỉ khi mật độ thật sự không đổi — không phải ở σ nhỏ nhất lưới."""
    _, ef = fitted("base", 0)
    assert not any("khó tách khỏi FE" in w for w in ef.warnings)
