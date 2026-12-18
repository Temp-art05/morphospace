"""CLI P4 qua CliRunner trên kho tổng hợp: label build → predict train → score → report."""

import pytest
from predict_fixture import make_synthetic_store
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.store import db, vectors

R = CliRunner()


@pytest.fixture
def env(ms_root, monkeypatch):
    monkeypatch.setenv("MS_ROOT", str(ms_root.root))
    monkeypatch.setenv("MS_DATA_DIR", str(ms_root.data_dir))
    monkeypatch.setenv("MS_MIN_FREE_GB", "0")
    monkeypatch.setenv("MS_PREDICT_N_BOOT", "200")
    monkeypatch.setenv("MS_PREDICT_N_ESTIMATORS", "60")
    return ms_root


def test_help_in_vietnamese():
    for cmd in (["label", "build"], ["predict", "train"], ["predict", "score"], ["predict", "report"]):
        out = R.invoke(app, [*cmd, "--help"])
        assert out.exit_code == 0, out.output
    assert "nhãn" in R.invoke(app, ["label", "--help"]).output.lower()
    assert "backend" in R.invoke(app, ["predict", "train", "--help"]).output


def test_train_before_labels_exits_2(env):
    c = db.connect(env.db_path)
    c.close()
    out = R.invoke(app, ["predict", "train", "--backend", "sklearn"])
    assert out.exit_code == 2 and "ms label build" in out.output
    out = R.invoke(app, ["predict", "score"])
    assert out.exit_code == 2 and "ms predict train" in out.output


def test_full_chain(env):
    c = db.connect(env.db_path)
    make_synthetic_store(c, vectors.connect(env.vectors_dir), n_creatives=60, weeks=5)
    c.close()
    out = R.invoke(app, ["label", "build"])
    assert out.exit_code == 0, out.output
    assert "nhóm" in out.output and "thắng" in out.output
    out = R.invoke(app, ["predict", "train", "--backend", "sklearn", "--seed", "3"])
    assert out.exit_code == 0, out.output
    assert "luật v1" in out.output
    assert "pr-" in out.output and "NDCG@5" in out.output and "lift" in out.output
    out = R.invoke(app, ["predict", "score"])
    assert out.exit_code == 0, out.output
    assert "60 creative" in out.output and "địa hình" in out.output
    out = R.invoke(app, ["predict", "score", "--creative", "nope"])
    assert out.exit_code == 2 and "sha256" in out.output
    out = R.invoke(app, ["predict", "score", "--creative", "f" * 64])
    assert out.exit_code == 0 and "bỏ 1 creative chưa có embedding" in out.output, out.output
    out = R.invoke(app, ["predict", "report"])
    assert out.exit_code == 0, out.output
    assert ".md" in out.output and ".json" in out.output
    assert list((env.data_dir / "reports").glob("predict-*.md"))


def test_unavailable_backend_exits_2(env, monkeypatch):
    from morphospace.predict import rank

    def boom():
        raise OSError("Library not loaded: @rpath/libomp.dylib")

    monkeypatch.setattr(rank, "_import_lightgbm", boom)
    c = db.connect(env.db_path)
    c.close()
    out = R.invoke(app, ["predict", "train", "--backend", "lightgbm"])
    assert out.exit_code == 2 and "libomp" in out.output
