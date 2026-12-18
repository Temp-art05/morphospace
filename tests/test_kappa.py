import dataclasses

import pytest

from morphospace.config import Budget
from morphospace.perceive import fakes, kappa


def test_cohen_kappa_hand_example():
    a = ["y", "y", "n", "n", "y"]
    b = ["y", "n", "n", "n", "y"]
    assert kappa.cohen_kappa(a, b) == pytest.approx(0.6154, abs=1e-4)


def test_kappa_perfect_and_inverse():
    assert kappa.cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    assert kappa.cohen_kappa(["y", "n", "y", "n"], ["n", "y", "n", "y"]) == pytest.approx(-1.0)


def test_list_kappa_is_mean_of_binary():
    a = [{"price"}, {"cta"}, {"price", "cta"}]
    b = [{"price"}, {"cta"}, {"price", "cta"}]
    assert kappa.list_kappa(a, b, ("price", "cta", "none")) == 1.0


class CountingClient(fakes.FakeTagClient):
    def __init__(self, con, **kw):
        super().__init__(**kw)
        self.con = con
        self.cost_rows_at_call: list[int] = []

    def tag(self, *a, **k):
        self.cost_rows_at_call.append(self.con.execute("SELECT count(*) FROM api_cost").fetchone()[0])
        return super().tag(*a, **k)


def test_run_kappa_with_fake_client(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    client = CountingClient(con, key="api", disagree=("narrative", "setting"))
    rep = kappa.run_kappa(con, cfg, client, sample=0.05, seed=0, min_n=1)
    assert rep.n_creatives == 1 and not rep.stopped
    # mỗi lần gọi client đều đã có dòng api_cost mới trước đó
    assert client.cost_rows_at_call == list(range(1, client.calls + 1))
    rows = {
        (r[0], r[1]): r[2] for r in con.execute("SELECT field, segment, kappa FROM tag_agreement").fetchall()
    }
    assert rows[("narrative", "full")] < 0.6 and rows[("polish", "full")] == 1.0
    status = dict(con.execute("SELECT field, status FROM tag_field_status WHERE segment='full'").fetchall())
    assert (
        status["narrative"] == "dropped" and status["setting"] == "dropped" and status["polish"] == "active"
    )
    assert con.execute("SELECT count(*) FROM model_run WHERE kind = 'perceive-kappa'").fetchone()[0] == 1
    api_tags = con.execute("SELECT count(*) FROM tag WHERE model = 'fake-api'").fetchone()[0]
    assert api_tags > 0


def test_budget_cap_stops_cleanly(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    cfg = dataclasses.replace(cfg, budget=Budget(monthly_usd=0.0005))
    client = fakes.FakeTagClient(key="api", disagree=("narrative",))
    rep = kappa.run_kappa(con, cfg, client, sample=0.2, seed=0)
    assert rep.stopped and rep.n_done == 0 and client.calls == 0
    assert "ngân sách" in rep.message
    assert con.execute("SELECT count(*) FROM tag_agreement").fetchone()[0] == 0


def test_dry_run_no_calls(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    client = fakes.FakeTagClient(key="api", disagree=("narrative",))
    rep = kappa.run_kappa(con, cfg, client, sample=0.1, dry_run=True)
    assert client.calls == 0 and rep.n_creatives == 2 and rep.est_usd > 0
    assert con.execute("SELECT count(*) FROM api_cost").fetchone()[0] == 0


def test_no_local_tags(con, ms_root):
    rep = kappa.run_kappa(con, ms_root, fakes.FakeTagClient(key="api"), sample=0.05)
    assert rep.n_creatives == 0 and "chưa có tag" in rep.message


def test_small_n_does_not_drop_fields(perceive_ran):
    """n=1 lệch ⇒ chỉ ghi κ (tạm), không đổi tag_field_status (mặc định min_n=30)."""
    cfg, con, _, _ = perceive_ran
    client = fakes.FakeTagClient(key="api", disagree=("narrative", "setting"))
    rep = kappa.run_kappa(con, cfg, client, sample=0.05, seed=0)
    assert rep.n_done == 1 and rep.dropped == []
    assert ("narrative", "full") in rep.provisional and "n < 30" in rep.message
    assert con.execute("SELECT count(*) FROM tag_agreement").fetchone()[0] > 0
    assert con.execute("SELECT count(*) FROM tag_field_status").fetchone()[0] == 0


class FailingOnce(fakes.FakeTagClient):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.bad: str | None = None

    def tag(self, item, segment, frames, schema, context):
        if self.bad is None:
            self.bad = item.creative_id
        if item.creative_id == self.bad:
            self.calls += 1
            raise RuntimeError("5xx giả")
        return super().tag(item, segment, frames, schema, context)


def test_api_error_skips_creative_keeps_run(perceive_ran):
    cfg, con, _, _ = perceive_ran
    client = FailingOnce(key="api", disagree=("narrative",))
    rep = kappa.run_kappa(con, cfg, client, sample=0.2, seed=0, min_n=1)
    assert rep.n_creatives == 4 and rep.n_failed == 1 and rep.n_done == 3
    assert "lỗi API" in rep.message
    assert con.execute("SELECT count(*) FROM model_run WHERE kind = 'perceive-kappa'").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM tag_agreement").fetchone()[0] > 0
