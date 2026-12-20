"""Domain store_listing chạy trọn vòng qua CLI (P9): import → perceive → space → label → predict train/score.

Kho ua_app (data_dir gốc) không bị tạo/ghi; chạy lại cả vòng không sinh nhãn/creative trùng.
"""

import json

from domain_fixture import N_EXP, N_VAR, write_fixture
from typer.testing import CliRunner

from morphospace import config
from morphospace.cli import app
from morphospace.store import db

R = CliRunner()
SL = ["--domain", "store_listing"]


def _ok(args):
    out = R.invoke(app, args)
    assert out.exit_code == 0, (args, out.output, out.exception)
    return out.output


def _loop(csv_path, files):
    out = _ok(["domains", "import", str(csv_path), *SL, "--files", str(files)])
    assert "store_listing: nhập" in out
    _ok(["perceive", "run", *SL, "--backend", "fake"])
    out = _ok(["space", "build", *SL, "--method", "pca"])
    assert f"{N_EXP * N_VAR} điểm" in out
    out = _ok(["label", "build", *SL])
    assert "luật store-listing-cvr-v1" in out
    out = _ok(["predict", "train", *SL])
    assert "nhãn luật store-listing-cvr-v1" in out
    _ok(["predict", "score", *SL])


def test_full_loop(ms_root, tmp_path):
    csv_path, files = write_fixture(tmp_path / "fx")
    _loop(csv_path, files)
    c = config.load(ms_root.root, domain="store_listing")
    assert not ms_root.db_path.exists()  # kho ua_app không bị tạo
    con = db.connect(c.db_path)
    q = lambda sql: con.execute(sql).fetchall()  # noqa: E731
    assert q("SELECT value FROM store_meta WHERE key='domain'") == [("store_listing",)]
    assert q("SELECT count(*), min(kind) FROM creative") == [(N_EXP * N_VAR, "image")]
    tags = {r[0] for r in q("SELECT DISTINCT field FROM tag")}
    assert {"screenshot_role", "device_frame", "caption_present"} <= tags and "people_count" not in tags
    assert q("SELECT DISTINCT segment FROM tag") == [("full",)]
    assert q("SELECT DISTINCT formula_version FROM axis_value") == [("store-listing-axes-v1",)]
    assert q("SELECT axes_version FROM space_model WHERE is_current") == [("store-listing-axes-v1",)]
    n_lab, n_win = q("SELECT count(*), count(*) FILTER (WHERE is_win) FROM label "
                     "WHERE rule_version = 'store-listing-cvr-v1'")[0]  # fmt: skip
    assert n_lab == N_EXP * N_VAR * 2 and n_win >= 1
    params = json.loads(q("SELECT params FROM model_run WHERE kind = 'predict'")[0][0])
    assert params["domain"] == "store_listing" and params["rule_version"] == "store-listing-cvr-v1"
    assert "axis_caption" in params["feature_names"] and "axis_pace" not in params["feature_names"]
    assert q("SELECT count(*) FROM prediction")[0][0] > 0
    snap = {t: q(f"SELECT count(*) FROM {t}")[0][0] for t in ("creative", "label", "listing_metric", "tag")}
    con.close()

    # chạy lại cả vòng: không trùng
    _loop(csv_path, files)
    con = db.connect(c.db_path)
    again = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in snap}
    con.close()
    assert again == snap
    assert not ms_root.db_path.exists()
