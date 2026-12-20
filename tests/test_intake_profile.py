"""Hồ sơ app (P14): backend giả tất định, sanitize trường nhạy cảm, Claude qua budget, cache, xác nhận."""

import json
from types import SimpleNamespace

import pytest
from intake_fixture import CLEANER, GEM, add_app

from morphospace.budget import BudgetExceeded
from morphospace.intake import profile as P
from morphospace.intake import taxonomy as T


def test_fake_backend_valid_genre_all_fields_deterministic(ms_root, con, tmp_path):
    add_app(con, GEM, cfg=ms_root, tmp=tmp_path, n_shots=2)
    tx = T.load(ms_root)
    p1 = P.build_profile(ms_root, con, GEM["id"])
    assert p1["status"] == "draft" and p1["version"] == 1 and p1["backend"] == "fake"
    assert tx.is_valid(p1["genre_path"]) and p1["genre_path"] == "game/puzzle/match3"
    assert set(P.PROFILE_FIELDS) <= set(p1["fields"])
    assert set(p1["fields"]["audience"]) <= set(P.AUDIENCE_KEYS)
    assert all(0 <= p1["confidence"][f] <= 1 for f in P.PROFILE_FIELDS)
    assert p1["fields"]["keywords"] and "gems" in p1["fields"]["keywords"]
    inp = P.profile_input(ms_root, con, GEM["id"], tx)
    assert P.FakeProfileBackend(tx).profile(inp) == P.FakeProfileBackend(tx).profile(inp)
    add_app(con, CLEANER)
    assert P.build_profile(ms_root, con, CLEANER["id"])["genre_path"] == "app/utility/cleaner"


def test_cache_same_input_no_new_version(ms_root, con):
    add_app(con, GEM)
    calls = []

    class Counting(P.FakeProfileBackend):
        def profile(self, inp):
            calls.append(1)
            return super().profile(inp)

    b = Counting(T.load(ms_root))
    P.build_profile(ms_root, con, GEM["id"], backend=b)
    P.build_profile(ms_root, con, GEM["id"], backend=b)
    assert len(calls) == 1
    assert con.execute("SELECT count(*) FROM app_profile").fetchone() == (1,)
    con.execute("UPDATE app SET description = description || ' Now with boosters.' WHERE id = ?", [GEM["id"]])
    assert P.build_profile(ms_root, con, GEM["id"], backend=b)["version"] == 2 and len(calls) == 2


def test_sanitize_drops_sensitive_keys_even_nested():
    tx = T.load()
    raw = {
        "genre_path": "game/puzzle/unknownleaf",
        "features": ["a", 3, "b"],
        "usp": "x",
        "race": "x",
        "ethnicity": "y",
        "skin_tone": "z",
        "foo": 1,
        "audience": {
            "segments": ["casual"],
            "gender": "f",
            "religion": "r",
            "health_status": "h",
            "sexual_orientation": "s",
            "age_band": "25-44",
            "languages": ["en"],
        },
        "confidence": {"genre_path": 1.7, "features": -1, "race": 0.9},
    }
    clean, dropped = P.sanitize(raw, tx)
    assert clean["genre_path"] == "game/puzzle/other"
    assert clean["features"] == ["a", "3", "b"] and clean["usp"] == ["x"]
    assert set(clean["audience"]) == {"segments", "age_band", "languages"}
    assert {
        "race",
        "ethnicity",
        "skin_tone",
        "foo",
        "audience.gender",
        "audience.religion",
        "audience.health_status",
        "audience.sexual_orientation",
    } <= set(dropped)
    assert clean["confidence"]["genre_path"] == 1.0 and clean["confidence"]["features"] == 0.0
    assert "race" not in clean["confidence"]


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.calls.append(kw)
        out = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps(out))]
        )


def _reply(genre="game/puzzle/match3", conf=0.9):
    return {
        "genre_path": genre,
        "features": ["swap gems"],
        "audience": {"segments": ["casual"], "race": "x"},
        "usp": ["relaxing"],
        "keywords": ["gem"],
        "tone": "calm",
        "monetization_hint": "ads",
        "confidence": {"genre_path": conf, "features": 0.8},
    }


def test_claude_charges_before_call_and_sanitizes(ms_root, con, tmp_path):
    add_app(con, GEM, cfg=ms_root, tmp=tmp_path, n_shots=2)
    client = FakeClient([_reply()])
    b = P.ClaudeProfileBackend(ms_root, con, T.load(ms_root), client=client)
    p = P.build_profile(ms_root, con, GEM["id"], backend=b)
    assert len(client.calls) == 1 and client.calls[0]["model"] == "claude-haiku-5-5"
    assert "race" not in p["fields"]["audience"] and p["backend"] == "claude"
    cost = con.execute("SELECT count(*), sum(usd), min(purpose) FROM api_cost").fetchone()
    assert cost == (1, pytest.approx(0.03), "app_profile")
    imgs = [c for c in client.calls[0]["messages"][0]["content"] if c["type"] == "image"]
    assert len(imgs) == 2


def test_claude_over_budget_never_calls(ms_root, con, monkeypatch):
    add_app(con, GEM)
    monkeypatch.setenv("MS_BUDGET_USD", "0.01")
    from morphospace import config

    cfg = config.load(ms_root.root)
    client = FakeClient([_reply()])
    with pytest.raises(BudgetExceeded):
        P.build_profile(
            cfg, con, GEM["id"], backend=P.ClaudeProfileBackend(cfg, con, T.load(cfg), client=client)
        )
    assert client.calls == []


def test_claude_low_confidence_escalates(ms_root, con):
    add_app(con, GEM)
    client = FakeClient([_reply("game/other", 0.2), _reply("game/puzzle/match3", 0.8)])
    p = P.build_profile(
        ms_root, con, GEM["id"], backend=P.ClaudeProfileBackend(ms_root, con, T.load(ms_root), client=client)
    )
    assert [c["model"] for c in client.calls] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert con.execute("SELECT count(*) FROM api_cost").fetchone() == (2,)
    assert p["genre_path"] == "game/puzzle/match3" and p["model"] == "claude-sonnet-5-5"


def test_confirm_with_edits_new_version_and_app_genre(ms_root, con):
    add_app(con, GEM)
    P.build_profile(ms_root, con, GEM["id"])
    with pytest.raises(P.ProfileError):
        P.confirm(ms_root, con, GEM["id"], edits={"genre_path": "game/puzzle/block", "gender": "m"})
    p = P.confirm(ms_root, con, GEM["id"], edits={"genre_path": "game/puzzle/block", "usp": ["combo"]})
    assert p["version"] == 2 and p["status"] == "confirmed" and p["genre_path"] == "game/puzzle/block"
    assert (
        p["fields"]["usp"] == ["combo"]
        and p["confidence"]["usp"] == 1.0
        and p["edited"] == ["genre_path", "usp"]
    )
    assert con.execute("SELECT genre_path FROM app WHERE id = ?", [GEM["id"]]).fetchone() == (
        "game/puzzle/block",
    )
    assert P.latest_confirmed(con, GEM["id"])["version"] == 2
    p3 = P.confirm(ms_root, con, GEM["id"])  # xác nhận lại không sửa ⇒ không tạo version
    assert p3["version"] == 2


def test_confirm_without_profile_errors(ms_root, con):
    add_app(con, GEM)
    with pytest.raises(LookupError):
        P.confirm(ms_root, con, GEM["id"])


def test_sanitize_drops_sensitive_values_in_audience():
    raw = {
        "features": ["unlock 50 skins", "health bar"],  # tính năng app: giữ
        "audience": {
            "segments": ["casual puzzlers", "phụ nữ gốc Á 25-34", "Hispanic moms"],
            "interests": ["racing games", "religion", "tôn giáo", "LGBT community"],
            "motivations": ["relax"],
        },
    }
    clean, dropped = P.sanitize(raw, T.load())
    aud = clean["audience"]
    assert aud["segments"] == ["casual puzzlers"] and aud["interests"] == ["racing games"]
    assert aud["motivations"] == ["relax"] and clean["features"] == ["unlock 50 skins", "health bar"]
    assert "audience.segments: 2 giá trị nhạy cảm" in dropped
    assert "audience.interests: 3 giá trị nhạy cảm" in dropped
    assert not any("Á" in d or "Hispanic" in d for d in dropped)  # không chép lại giá trị nhạy cảm
