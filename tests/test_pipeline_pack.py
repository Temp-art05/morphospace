"""Gói kết quả (P14): đủ mục bắt buộc + tệp; số có khoảng hoặc "—"; nhãn [tương quan]; bước skipped được liệt
kê;
5–10 concept hoặc ghi lý do; chạy lại cùng ngày ghi đè, không nhân đôi `app_pack`."""

import csv
import json
import re
from datetime import date

import pytest
from conftest import make_png
from intake_fixture import GEM, add_app

from morphospace.intake import profile as P
from morphospace.pipeline import pack as K
from morphospace.pipeline import run_app as R
from morphospace.pipeline import steps as S
from morphospace.store import db
from morphospace.store.media import MediaStore


def _seed(cfg, tmp_path, n_cand: int):
    con = db.connect(cfg.db_path)
    add_app(con, GEM, cfg=cfg, tmp=tmp_path, n_shots=1)
    sha, _ = MediaStore(cfg.media_dir, 0).put(make_png(tmp_path / "icon.png", seed=9))
    con.execute("INSERT INTO app_media VALUES (?, 'icon', 0, ?, NULL)", [GEM["id"], sha])
    P.build_profile(cfg, con, GEM["id"])
    P.confirm(cfg, con, GEM["id"])
    ids = []
    for i in range(n_cand):
        cid = f"cand-{i}"
        draft, _ = MediaStore(cfg.media_dir, 0).put(make_png(tmp_path / f"d{i}.png", seed=40 + i))
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'generated')", [draft])
        brief = {
            "title": f"Concept {i}",
            "hook": "Hook",
            "concept": "Ý tưởng",
            "visual": "Hình",
            "cta": "Tải",
        }
        con.execute(
            "INSERT INTO candidate (id, status, geo, near_creative_id, x, y, fitness, fitness_lo, "
            "fitness_hi, "
            "predicted_score, brief, creative_id) VALUES (?, 'queued', 'DE', 'abc', ?, ?, ?, ?, ?, ?, ?, ?)",
            [cid, float(i), float(i), 0.5 + i / 10, 0.4, 0.9, 0.6, json.dumps(brief), draft],
        )
        ids.append(cid)
    con.execute(
        "INSERT INTO recommendation (id, week, app_id, kind, target, action, rationale, confidence, "
        "evidence, "
        "rank) VALUES ('rec-1', '2026-12-14', ?, 'creative_new', 'cand-0', 'Đưa vào test', 'vùng trống', "
        "0.6, "
        "'correlational', 1)",
        [GEM["id"]],
    )
    con.close()
    return ids


def _steps(ids):
    outs = {
        "generate": {"candidate_ids": ids},
        "dynamics": {
            "coldstart": {
                "cold_start": True,
                "prior": {
                    "node": "game/puzzle/match3",
                    "borrowed_from": "game/puzzle",
                    "n_labels": 120,
                    "top_clusters": [{"cluster": 1, "p": 0.4}],
                },
                "density": {"clusters": {"1": {"ad_days": 30.0, "level": "đông"}}},
                "warnings": [],
            }
        },
        "decide": {"recommendation_ids": ["rec-1"]},
    }
    out = []
    for s in S.STEPS:

        def fn(ctx, key=s.key):
            if key == "budget":
                raise R.Skip("chưa có số liệu geo")
            return R.StepResult("done", outs.get(key, {}))

        out.append(R.Step(s.key, s.no, s.needs, fn))
    return out


@pytest.mark.parametrize("n_cand", [6, 3])
def test_pack_sections_files_numbers(ms_root, tmp_path, n_cand):
    ids = _seed(ms_root, tmp_path, n_cand)
    rep = R.run(ms_root, GEM["id"], steps=_steps(ids))
    con = db.connect(ms_root.db_path)
    d = K.write_pack(ms_root, con, GEM["id"], today=date(2026, 12, 20))
    assert d == ms_root.packs_dir / f"{GEM['id']}-20261220"
    names = {f["name"] for f in K.list_files(d)}
    assert {
        "report.md",
        "profile.json",
        "competitors.csv",
        "concepts.csv",
        "geos.csv",
        "budget.csv",
        "board.csv",
        "map.png",
    } - names == {"map.png"}  # chưa có bản đồ ⇒ không vẽ, có lý do
    assert "images/icon.png" in names and sum(n.startswith("images/concept-") for n in names) == n_cand
    text = (d / "report.md").read_text()
    for sec in K.REQUIRED_SECTIONS:
        assert sec in text
    assert "Không vẽ được bản đồ" in text and "[tương quan]" in text
    assert "⑨ Ngân sách & geo: bỏ qua — chưa có số liệu geo" in text
    assert "mượn hệ gen dòng `game/puzzle`" in text
    for sec in ("## Concept đề xuất", "## Ngân sách, geo, giai đoạn"):
        body = text.split(sec, 1)[1].split("\n## ", 1)[0]
        for line in body.splitlines():
            if re.search(r"\d+\.\d+", line):
                assert "…" in line or "—" in line, line
    if n_cand < 5:
        assert f"Chỉ có {n_cand} concept" in text
    rows = list(csv.DictReader(open(d / "concepts.csv", encoding="utf-8")))
    assert len(rows) == n_cand and rows[0]["evidence"] == "correlational" and rows[0]["image"]
    assert json.loads((d / "profile.json").read_text())["profile"]["status"] == "confirmed"
    # chạy lại cùng ngày: ghi đè thư mục, không nhân đôi app_pack
    (d / "stale.txt").write_text("x")
    K.write_pack(ms_root, con, GEM["id"], run_id=rep.run_id, today=date(2026, 12, 20))
    assert not (d / "stale.txt").exists()
    assert con.execute("SELECT count(*) FROM app_pack").fetchone() == (1,)
    assert K.latest_pack(con, GEM["id"])[1] == rep.run_id
    con.close()


def test_pack_without_run_errors(ms_root, con):
    add_app(con, GEM)
    with pytest.raises(LookupError, match="ms app run"):
        K.write_pack(ms_root, con, GEM["id"])


def test_pack_out_never_wipes_foreign_dir(ms_root, tmp_path):
    ids = _seed(ms_root, tmp_path, 3)
    R.run(ms_root, GEM["id"], steps=_steps(ids))
    out = tmp_path / "Desktop"
    out.mkdir()
    (out / "mine.txt").write_text("đừng xoá")
    con = db.connect(ms_root.db_path)
    try:
        d = K.write_pack(ms_root, con, GEM["id"], out=out, today=date(2026, 12, 20))
        assert d == out / f"{GEM['id']}-20261220" and (out / "mine.txt").read_text() == "đừng xoá"
        assert ".morphospace-pack" not in {f["name"] for f in K.list_files(d)}
        K.write_pack(ms_root, con, GEM["id"], out=out, today=date(2026, 12, 20))  # gói của mình: ghi đè được
        foreign = out / f"{GEM['id']}-20261221"
        foreign.mkdir()
        (foreign / "x.txt").write_text("lạ")
        with pytest.raises(FileExistsError):
            K.write_pack(ms_root, con, GEM["id"], out=out, today=date(2026, 12, 21))
        assert (foreign / "x.txt").read_text() == "lạ"
    finally:
        con.close()
