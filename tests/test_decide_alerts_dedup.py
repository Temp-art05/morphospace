"""Chống báo lặp (P12): chạy lại cùng ngày không tạo mới; luật trạng thái tự đóng; tái phát sớm ⇒ mở lại."""

from datetime import datetime, timedelta

import decide_fixture as F
import pytest

from morphospace.config import Alerts
from morphospace.decide import alerts as AL

D = F.TODAY
T0 = datetime(2026, 12, 1, 8, 0)


@pytest.fixture
def seeded(con):
    F.seed(con)
    return con


def _count(con) -> int:
    return con.execute("SELECT count(*) FROM alert").fetchone()[0]


def test_second_run_same_day_is_all_repeated(seeded):
    r1 = AL.raise_alerts(seeded, D, Alerts(), now=T0)
    n = len(r1.new)
    assert n >= 8 and r1.repeated == [] and _count(seeded) == n
    r2 = AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=1))
    assert (len(r2.new), len(r2.repeated), len(r2.reopened)) == (0, n, 0)
    assert seeded.execute("SELECT min(seen_count), max(seen_count) FROM alert").fetchone() == (2, 2)
    assert _count(seeded) == n
    assert len(AL.list_alerts(seeded)) == n


def test_state_rule_resolves_and_reopens_within_window(seeded):
    AL.raise_alerts(seeded, D, Alerts(), now=T0)
    seeded.execute("UPDATE config_snapshot SET learning_status = NULL WHERE ext_id = 'c_lrn'")
    r = AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=1))
    assert "learning_limited:meta|campaign|c_lrn" in r.resolved
    st = seeded.execute("SELECT status FROM alert WHERE kind = 'learning_limited'").fetchone()
    assert st == ("resolved",)
    seeded.execute("UPDATE config_snapshot SET learning_status = 'learning_limited' WHERE ext_id = 'c_lrn'")
    n = _count(seeded)
    r = AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=3))
    assert [a.kind for a in r.reopened] == ["learning_limited"] and _count(seeded) == n
    assert seeded.execute(
        "SELECT status, seen_count FROM alert WHERE kind = 'learning_limited'"
    ).fetchone() == ("open", 2)


def test_state_rule_recurs_after_window_counts_as_new(seeded):
    AL.raise_alerts(seeded, D, Alerts(), now=T0)
    seeded.execute("UPDATE config_snapshot SET learning_status = NULL WHERE ext_id = 'c_lrn'")
    AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=1))
    seeded.execute("UPDATE config_snapshot SET learning_status = 'learning_limited' WHERE ext_id = 'c_lrn'")
    r = AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=10))
    assert "learning_limited" in [a.kind for a in r.new] and r.reopened == []


def test_new_day_closes_old_daily_alerts(seeded):
    AL.raise_alerts(seeded, D - timedelta(days=1), Alerts(), now=T0)
    AL.raise_alerts(seeded, D, Alerts(), now=T0 + timedelta(hours=1))
    days = {r["day"] for r in AL.list_alerts(seeded) if r["kind"] in AL.DAILY}
    assert days == {D}
