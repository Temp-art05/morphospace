"""CLI `ms space build|add`, `ms serve` (end-to-end trên ảnh thật nhỏ + backend giả, không mạng/model)."""

import duckdb
from conftest import make_png
from typer.testing import CliRunner

from morphospace.cli import app

runner = CliRunner()


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def _points(cfg):
    con = duckdb.connect(str(cfg.db_path), read_only=True)
    try:
        return {
            r[0]: (r[1], r[2]) for r in con.execute("SELECT creative_id, x, y FROM space_point").fetchall()
        }
    finally:
        con.close()


def test_end_to_end_build_then_add(ms_root, tmp_path):
    imgs = [make_png(tmp_path / f"i{i}.png", seed=i, size=48) for i in range(12)]
    _ok(["init"])
    _ok(["media", "add", *map(str, imgs)])
    _ok(["perceive", "run", "--backend", "fake"])
    out = _ok(["space", "build"])
    assert "12 điểm" in out and "cụm" in out and "sp-" in out
    before = _points(ms_root)
    assert len(before) == 12
    new = make_png(tmp_path / "new.png", seed=99, size=48)
    _ok(["media", "add", str(new)])
    _ok(["perceive", "run", "--backend", "fake"])
    out = _ok(["space", "add"])
    assert "1 điểm mới" in out
    after = _points(ms_root)
    assert len(after) == 13 and {k: after[k] for k in before} == before


def test_build_empty_store_exit2(ms_root):
    _ok(["init"])
    r = runner.invoke(app, ["space", "build"])
    assert r.exit_code == 2 and "ms perceive run" in r.output
    r = runner.invoke(app, ["space", "add"])
    assert r.exit_code == 2 and "ms space build" in r.output


def test_serve_calls_uvicorn_on_loopback(ms_root, monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app_, **kw: calls.append(kw))
    _ok(["serve"])
    assert calls == [{"host": "127.0.0.1", "port": 8765, "log_level": "info"}]
    out = _ok(["serve", "--host", "0.0.0.0", "--port", "9000"])
    assert "không có đăng nhập" in out and calls[-1]["port"] == 9000
    assert "Usage" in runner.invoke(app, ["serve", "--help"]).output
