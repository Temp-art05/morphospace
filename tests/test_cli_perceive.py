import re

from conftest import make_color_png
from typer.testing import CliRunner

from morphospace.cli import app

runner = CliRunner()


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output + repr(r.exception)
    return r.output


def test_help_vietnamese():
    out = _ok(["perceive", "--help"])
    assert "Nhận thức" in out
    for cmd in ("run", "status", "kappa", "bench"):
        assert cmd in out
        sub = _ok(["perceive", cmd, "--help"])
        assert re.search(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", sub)


def _close(con):
    con.close()


def test_run_status_rerun(perceive_env):
    cfg, con, ids = perceive_env
    con.close()
    out = _ok(["perceive", "run", "--backend", "fake", "--stages", "color,quality"])
    assert re.search(rf"{len(ids)} creative · {2 * len(ids)} khâu chạy · 0 bỏ qua \(cache\)", out), out
    out = _ok(["perceive", "run", "--backend", "fake", "--stages", "color,quality"])
    assert re.search(rf"0 khâu chạy · {2 * len(ids)} bỏ qua \(cache\)", out), out
    out = _ok(["perceive", "status"])
    assert "color" in out and "done" in out and "unavailable" in out


def test_run_unknown_stage(perceive_env):
    perceive_env[1].close()
    r = runner.invoke(app, ["perceive", "run", "--backend", "fake", "--stages", "nope"])
    assert (
        r.exit_code != 0 and "nope" in r.output and r.exception is None or isinstance(r.exception, SystemExit)
    )


def test_kappa_fake(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    con.close()
    out = _ok(["perceive", "kappa", "--sample", "0.05", "--provider", "fake"])
    assert "κ" in out and "bỏ" in out
    out = _ok(["perceive", "kappa", "--sample", "0.05", "--provider", "fake", "--dry-run"])
    assert "dry-run" in out


def test_bench_ocr_fake(ms_root, tmp_path):
    d = tmp_path / "b"
    make_color_png(d / "a.png", [((0, 0, 0), 0.5), ((255, 255, 255), 0.5)])
    (d / "a.txt").write_text("SALE")
    _ok(["init"])
    out = _ok(["perceive", "bench", "ocr", str(d), "--backend", "fake"])
    assert "CER" in out and "0.000" in out


def test_not_initialised(ms_root):
    r = runner.invoke(app, ["perceive", "status"])
    assert r.exit_code != 0
    assert "ms init" in r.output
    assert not isinstance(r.exception, Exception) or isinstance(r.exception, SystemExit)
