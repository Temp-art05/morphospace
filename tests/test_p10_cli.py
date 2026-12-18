"""CLI P10: `ms ingest snapshot|revenue|fx`, `ms ua status` trên kho tạm + transport giả."""

from __future__ import annotations

import pytest
from conftest import FIXTURES
from test_revenue import ADMOB_ENV, admob_routes
from typer.testing import CliRunner

from morphospace.cli import app
from morphospace.ingest import registry
from morphospace.store import db

runner = CliRunner()


@pytest.fixture
def cli_fake(fake_api, monkeypatch, ms_root):
    monkeypatch.setattr(registry, "TEST_TRANSPORT", fake_api.transport)
    monkeypatch.setattr(registry, "TEST_SLEEP", lambda s: None)
    return fake_api


def q(ms_root, sql, params=None):
    con = db.connect(ms_root.db_path)
    try:
        return con.execute(sql, params or []).fetchall()
    finally:
        con.close()


@pytest.mark.parametrize(
    "args",
    [
        ["ingest", "snapshot"],
        ["ingest", "revenue"],
        ["ingest", "fx"],
        ["ingest", "alias"],
        ["ua"],
        ["ua", "status"],
    ],
)
def test_help(args, ms_root):
    r = runner.invoke(app, [*args, "--help"])
    assert r.exit_code == 0 and "Usage" in r.output


def test_revenue_admob_cli(cli_fake, ms_root, monkeypatch):
    for k, v in ADMOB_ENV.items():
        monkeypatch.setenv(k, v)
    admob_routes(cli_fake)
    args = ["ingest", "revenue", "admob", "--since", "2026-12-10", "--until", "2026-12-11"]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    assert "47.75 USD" in r.output  # 30 + 4.5 + 12.25 + 1
    assert not any(v in r.output for v in ADMOB_ENV.values() if v.startswith(("c", "r")))
    runner.invoke(app, args)
    assert q(ms_root, "SELECT count(*), sum(revenue_usd) FROM revenue_daily WHERE source='admob'") == [
        (4, 47.75)
    ]
    by_geo = dict(q(ms_root, "SELECT geo, sum(revenue_usd) FROM revenue_daily GROUP BY geo"))
    assert by_geo == {"VN": 42.25, "TH": 4.5, "US": 1.0}


def test_revenue_admob_missing_key(cli_fake, ms_root, monkeypatch):
    monkeypatch.setenv("ADMOB_CLIENT_ID", "cid")
    r = runner.invoke(app, ["ingest", "revenue", "admob"])
    assert r.exit_code == 2
    assert "ADMOB_REFRESH_TOKEN" in r.output and "cid" not in r.output.replace("ADMOB_CLIENT_ID", "")


def test_revenue_manual_and_fx_cli(cli_fake, ms_root):
    r = runner.invoke(app, ["ingest", "fx", str(FIXTURES / "revenue" / "fx.csv")])
    assert r.exit_code == 0 and "3/3" in r.output, r.output
    r = runner.invoke(app, ["ingest", "revenue", "manual", str(FIXTURES / "revenue" / "manual.csv")])
    assert r.exit_code == 0, r.output
    assert "2/5" in r.output and "dòng 4" in r.output
    assert q(ms_root, "SELECT count(*) FROM fx_rate") == [(3,)]
    assert q(ms_root, "SELECT geo, round(revenue_usd, 4) FROM revenue_daily ORDER BY geo") == [
        ("TH", 3.5),
        ("VN", 10.25),
    ]


def test_revenue_bad_source(ms_root):
    r = runner.invoke(app, ["ingest", "revenue", "mmp"])
    assert r.exit_code == 2


def test_ua_status_empty(ms_root):
    r = runner.invoke(app, ["ua", "status"])
    assert r.exit_code == 0 and "ms ingest snapshot" in r.output


def test_ua_status_table(ms_root):
    con = db.connect(ms_root.db_path)
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, name, app_id) "
        "VALUES ('meta','campaign','A','Camp A','com.x')"
    )
    con.execute(
        "INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, spend, installs, currency) "
        "VALUES ('2026-12-10', 'meta', 'A', 'VN', 100, 50, 'USD')"
    )
    con.execute(
        "INSERT INTO revenue_daily (date, app_id, geo, source, revenue_usd, impressions) "
        "VALUES ('2026-12-10', 'com.x', 'VN', 'admob', 30, 10000)"
    )
    con.execute(
        "INSERT INTO config_snapshot (date, network, level, ext_id, stage) "
        "VALUES ('2026-12-10','meta','campaign','A','scale')"
    )
    con.close()
    r = runner.invoke(app, ["ua", "status", "--app", "com.x"])
    assert r.exit_code == 0, r.output
    head, line = r.output.splitlines()[:2]
    for col in ("campaign", "geo", "spend", "installs", "CPI", "revenue", "ROAS", "eCPM", "giai đoạn"):
        assert col in head
    assert "Camp A" in line and "100.00" in line and "2.00" in line and "0.30" in line and "3.00" in line
    assert line.rstrip().endswith("scale")
    assert "ước tính" in r.output
    assert runner.invoke(app, ["ua", "status", "--geo", "TH"]).output.count("Camp A") == 0


# ---- snapshot 6 mạng hai ngày (fixture tests/p10_routes.py) ---------------------------------------------


def _snap(day: str):
    return runner.invoke(app, ["ingest", "snapshot", "--date", day])


def _counts(ms_root):
    return [
        q(ms_root, f"SELECT count(*) FROM {t}")[0][0]
        for t in ("config_snapshot", "change_event", "campaign_geo_daily")
    ]


def test_snapshot_two_days_change_events(cli_fake, ms_root, monkeypatch):
    from p10_routes import ENV, all_routes, set_env

    set_env(monkeypatch, *ENV)
    all_routes(cli_fake, day=1)
    r1 = _snap("2026-12-10")
    assert r1.exit_code == 0, r1.output
    all_routes(cli_fake, day=2)
    r2 = _snap("2026-12-11")
    assert r2.exit_code == 0, r2.output
    nets = q(ms_root, "SELECT date, count(DISTINCT network) FROM config_snapshot GROUP BY 1 ORDER BY 1")
    assert [n for _, n in nets] == [6, 6]
    diff = q(
        ms_root,
        "SELECT network, ext_id, field, old, new FROM change_event WHERE source='diff' ORDER BY network",
    )
    assert diff == [
        ("meta", "as_1", "budget", "50", "60"),
        ("tiktok", "tg_1", "geos", '["TH", "VN"]', '["VN"]'),
        ("unity", "ucmp_1", "status", "ACTIVE", "PAUSED"),
    ]
    api = q(ms_root, "SELECT network, count(*) FROM change_event WHERE source='api' GROUP BY 1 ORDER BY 1")
    assert api == [("google_ads", 3), ("meta", 3)]
    assert q(ms_root, "SELECT field, old, new FROM change_event WHERE source='api' AND ext_id='as_1'") == [
        ("budget", "50.0", "60.0")
    ]
    assert q(ms_root, "SELECT source, ext_app_id, app_id FROM app_alias ORDER BY 1") == [
        ("meta", "app_9", "123"),
        ("tiktok", "tapp_1", "com.example.tt"),
        ("unity", "uapp_1", "com.example.one"),
    ]
    before = _counts(ms_root)
    r3 = _snap("2026-12-11")
    assert r3.exit_code == 0, r3.output
    assert _counts(ms_root) == before
    # giai đoạn đã điền, Unity campaign tạm dừng ⇒ stopped
    assert q(
        ms_root,
        "SELECT count(*) FROM config_snapshot WHERE date='2026-12-11' AND level IN "
        "('campaign','adset') AND stage IS NULL",
    ) == [(0,)]
    assert q(ms_root, "SELECT stage FROM config_snapshot WHERE date='2026-12-11' AND ext_id='ucmp_1'") == [
        ("stopped",)
    ]
    # số geo thật, không có 'ALL'; tổng khớp fixture
    assert q(ms_root, "SELECT count(*) FROM campaign_geo_daily WHERE geo='ALL'") == [(0,)]
    assert q(
        ms_root,
        "SELECT round(sum(spend), 2), sum(installs) FROM campaign_geo_daily "
        "WHERE network='meta' AND geo='US'",
    ) == [(22.0, 11.0)]
    # bí mật không lọt ra output
    for v in ("test-token", "csecret", "refresh-tok", "test-secret"):
        assert v not in r1.output + r2.output
    # mọi request: GET hoặc POST đọc trong allowlist
    from morphospace.ingest.http import assert_read_only

    for req in cli_fake.requests:
        assert_read_only(req.method, str(req.url))
    r = runner.invoke(app, ["ua", "status", "--until", "2026-12-11"])
    assert r.exit_code == 0, r.output
    assert "stopped" in r.output and "ước tính" in r.output


def test_snapshot_missing_all_keys_exit_2(cli_fake, ms_root):
    r = _snap("2026-12-10")
    assert r.exit_code == 2
    assert "META_ACCESS_TOKEN" in r.output and "UNITY_ORG_ID" in r.output


def test_snapshot_some_networks_missing_key(cli_fake, ms_root, monkeypatch):
    from p10_routes import all_routes, set_env

    set_env(monkeypatch, "meta")
    all_routes(cli_fake, day=1)
    r = _snap("2026-12-10")
    assert r.exit_code == 0, r.output
    assert "bỏ qua" in r.output and "TIKTOK_ACCESS_TOKEN" in r.output
    assert q(ms_root, "SELECT DISTINCT network FROM config_snapshot") == [("meta",)]


def test_ingest_alias_cli(ms_root, tmp_path):
    f = tmp_path / "alias.csv"
    f.write_text("source,ext_app_id,app_id\nmeta,fb_1,com.x\nTikTok,tt_9,123\n,x,y\n", encoding="utf-8")
    r = runner.invoke(app, ["ingest", "alias", str(f)])
    assert r.exit_code == 0, r.output
    assert "ghi 2/3" in r.output and "bỏ 1" in r.output
    assert q(ms_root, "SELECT source, ext_app_id, app_id FROM app_alias ORDER BY 1") == [
        ("meta", "fb_1", "com.x"),
        ("tiktok", "tt_9", "123"),
    ]
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    assert runner.invoke(app, ["ingest", "alias", str(bad)]).exit_code == 2
