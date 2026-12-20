"""Sổ thí nghiệm (P7): đăng ký giả thuyết từ cặp đối chứng → xuất gói A/B → nhập kết quả → posterior.

D-8: Morphospace KHÔNG tạo test trên nền tảng. `export` chỉ ghi file (creative + manifest CSV + hướng dẫn);
người tự dựng A/B (Meta A/B test, TikTok Split Test, Google Experiments …) rồi xuất kết quả CSV để `import`.
D-5: kết luận nhân quả lấy từ đây (thí nghiệm), không từ DML quan sát.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from morphospace.causal import bayes
from morphospace.causal.data import genre_of
from morphospace.causal.effects import latest_effect

ARMS = ("A", "B")
REQUIRED_COLS = ("experiment_id", "arm", "impressions", "installs")
OPTIONAL_COLS = ("clicks", "spend", "date")
NO_DATE = date(1970, 1, 1)  # kết quả không có cột ngày ⇒ một dòng/arm
MANIFEST_COLS = ("experiment_id", "arm", "creative_id", "file", "sha256", "network", "hypothesis", "axis",
                 "delta", "metric", "split", "min_impressions_per_arm")  # fmt: skip
NETWORK_GUIDE = {
    "meta": "Meta Ads Manager → Experiments → A/B test: chọn 'Creative' làm biến, mỗi arm một ad set "
    "giống hệt nhau, chỉ khác file creative; chia 50/50.",
    "tiktok": "TikTok Ads Manager → Split Test: biến 'Creative', hai ad group giống hệt nhau, "
    "chia ngân sách đều.",
    "google": "Google Ads → Experiments (App campaign): tạo bản thử nghiệm, đổi đúng asset này, chia 50/50.",
    "applovin": "AppLovin: tạo creative set riêng cho mỗi arm trong cùng campaign, ngân sách/geo như nhau.",
    "mintegral": "Mintegral: tạo creative set riêng cho mỗi arm trong cùng offer, ngân sách/geo như nhau.",
    "unity": "Unity Ads: tạo creative pack riêng cho mỗi arm trong cùng campaign, ngân sách/geo như nhau.",
}


@dataclass
class ImportReport:
    path: str
    sha: str
    n_rows: int = 0
    experiments: list[str] = field(default_factory=list)
    statuses: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _refuse_ua(e: dict) -> None:
    """Thí nghiệm UA (P11, type `ua_*`) không đi qua luồng A/B creative của P7."""
    if str(e.get("type") or "").startswith("ua_"):
        raise ValueError(
            f"thí nghiệm UA {e['id']} ({e['type']}) không dùng `ms exp import/recompute` — "
            "đọc bằng `ms ua experiment read`"
        )


def _new_id() -> str:
    return f"exp-{uuid.uuid4().hex[:10]}"


def _get(con, exp_id: str) -> dict:
    row = con.execute(
        "SELECT id, network, type, hypothesis, axis, arms, status, result, genre, metric, delta, prior, "
        "effect_run_id, created_at, exported_at, updated_at FROM experiment WHERE id = ?",
        [exp_id],
    ).fetchone()
    if row is None:
        raise KeyError(f"không có thí nghiệm {exp_id}")
    keys = ("id", "network", "type", "hypothesis", "axis", "arms", "status", "result", "genre", "metric",
            "delta", "prior", "effect_run_id", "created_at", "exported_at", "updated_at")  # fmt: skip
    d = dict(zip(keys, row, strict=True))
    for k in ("arms", "result", "prior"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def genre_for_creative(con, cfg, creative_id: str) -> str:
    """Dòng app của creative = dòng của app tiêu nhiều nhất cho nó (theo cây ad); không có số liệu ⇒ `all`."""
    from morphospace.label.rules import UNITS_SQL

    row = con.execute(
        f"SELECT u.app_id, a.genre_path FROM ({UNITS_SQL}) u LEFT JOIN app a ON a.id = u.app_id "
        "WHERE u.creative_id = ? GROUP BY ALL ORDER BY sum(u.spend) DESC LIMIT 1",
        [None, None, None, None, creative_id],
    ).fetchone()
    return genre_of(row[1], cfg.causal.genre_level) if row and row[0] else "all"


def dml_prior(eff, cfg) -> tuple[float, float]:
    """Prior từ DML quan sát: N(θ, √(se² + τ²)).

    se của DML chỉ phản ánh nhiễu lấy mẫu; nhiễu chưa đo (confounding, bad control như spend) không nằm
    trong đó. Dùng se trần thì một DML se hẹp lấn át cả A/B — trái D-5 (kết luận qua thí nghiệm, DML chỉ
    xếp ưu tiên). τ = `[causal] prior_tau` nới prior để một A/B đủ mạnh kéo được posterior.
    """
    tau = cfg.causal.prior_tau
    return float(eff[0]), float((float(eff[1]) ** 2 + tau**2) ** 0.5)


def _prior(con, cfg, genre: str, axis: str, metric: str) -> dict:
    row = con.execute(
        "SELECT mu, sd FROM causal_posterior WHERE genre = ? AND axis = ? AND metric = ?",
        [genre, axis, metric],
    ).fetchone()
    if row:
        return {"mu": row[0], "sd": row[1], "source": "posterior"}
    eff = latest_effect(con, genre, axis, metric)
    if eff:
        mu, sd = dml_prior(eff, cfg)
        return {"mu": mu, "sd": sd, "se": eff[1], "source": "dml", "run_id": eff[2]}
    return {"mu": 0.0, "sd": 1.0, "source": "weak"}


def new(con, cfg, *, pair: tuple[str, str], network: str, metric: str | None = None,
        hypothesis: str | None = None) -> str:  # fmt: skip
    base, edited = pair
    if base == edited:
        raise ValueError(f"cặp {base}:{edited} có gốc trùng bản sửa — không có gì để so")
    row = con.execute(
        "SELECT axis, delta, status, achieved_delta, experiment_id FROM cf_pair "
        "WHERE base_id = ? AND edited_id = ?",
        [base, edited],
    ).fetchone()
    if row is None:
        raise ValueError(f"không có cặp đối chứng {base}:{edited} — tạo bằng `ms causal edit` trước")
    axis, delta_s, status, achieved, exp_old = row
    if status != "accepted":
        raise ValueError(
            f"cặp {base}:{edited} có trạng thái {status} (rò quá ngưỡng) — không dùng cho thí nghiệm"
        )
    if exp_old:
        raise ValueError(f"cặp {base}:{edited} đã thuộc thí nghiệm {exp_old}")
    metric = metric or cfg.causal.metric
    if metric not in ("ipm", "ctr"):
        raise ValueError(f"metric phải là ipm | ctr, nhận {metric!r}")
    delta = float(delta_s)
    # δ dùng để quy lift về "mỗi đơn vị trục": ưu tiên Δ đo được nếu cùng dấu và đủ lớn
    if achieved is not None and achieved * delta > 0 and abs(achieved) >= 0.05:
        delta = float(achieved)
    genre = genre_for_creative(con, cfg, base)
    prior = _prior(con, cfg, genre, axis, metric)
    hyp = hypothesis or f"Đổi trục {axis} {delta:+.2f} làm {metric.upper()} thay đổi (dòng {genre})"
    eid = _new_id()
    arms = [{"arm": "A", "creative_id": base}, {"arm": "B", "creative_id": edited}]
    con.execute(
        "INSERT INTO experiment (id, network, type, hypothesis, axis, arms, status, genre, metric, delta, "
        "prior, effect_run_id, updated_at) VALUES (?, ?, 'ab', ?, ?, ?, 'draft', ?, ?, ?, ?, ?, now())",
        [eid, network, hyp, axis, json.dumps(arms), genre, metric, delta, json.dumps(prior),
         prior.get("run_id")],
    )  # fmt: skip
    con.execute(
        "UPDATE cf_pair SET experiment_id = ? WHERE base_id = ? AND edited_id = ?", [eid, base, edited]
    )
    return eid


def export(con, cfg, exp_id: str, out_dir: Path) -> Path:
    from morphospace.perceive.pipeline import media_path
    from morphospace.store.media import sha256_file

    e = _get(con, exp_id)
    d = Path(out_dir) / exp_id
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in e["arms"]:
        cid = arm["creative_id"]
        kind = con.execute("SELECT kind FROM creative WHERE id = ?", [cid]).fetchone()
        src = media_path(cfg, cid, kind[0] if kind else "image")
        if src is None:
            raise FileNotFoundError(f"không thấy file creative {cid} trong kho media")
        dst = d / f"{exp_id}_{arm['arm']}{src.suffix.lower()}"
        shutil.copyfile(src, dst)
        rows.append({"experiment_id": exp_id, "arm": arm["arm"], "creative_id": cid, "file": dst.name,
                     "sha256": sha256_file(dst), "network": e["network"], "hypothesis": e["hypothesis"],
                     "axis": e["axis"], "delta": e["delta"], "metric": e["metric"], "split": "50/50",
                     "min_impressions_per_arm": cfg.causal.min_exp_impressions})  # fmt: skip
    manifest = d / f"manifest_{e['network']}.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(MANIFEST_COLS))
        w.writeheader()
        w.writerows(rows)
    guide = NETWORK_GUIDE.get(
        e["network"], "Dựng A/B trên nền tảng: hai nhóm giống hệt nhau, chỉ khác creative."
    )
    (d / "README.txt").write_text(
        f"Thí nghiệm {exp_id} — {e['hypothesis']}\n\n"
        f"Arm A = creative gốc, arm B = creative đã đổi trục {e['axis']} ({e['delta']:+.2f}).\n"
        f"Cách dựng ({e['network']}): {guide}\n"
        f"Mỗi arm nên đạt ≥ {cfg.causal.min_exp_impressions} lượt hiển thị trước khi kết luận.\n\n"
        "Morphospace KHÔNG tự tạo test trên nền tảng (D-8): bạn tự dựng, rồi xuất kết quả CSV với cột\n"
        "experiment_id, arm, impressions, installs (tuỳ chọn: clicks, spend, date) và chạy\n"
        f"`ms exp import <file.csv>`.\n",
        encoding="utf-8",
    )
    if e["status"] in ("draft", "exported"):
        con.execute(
            "UPDATE experiment SET status = 'exported', exported_at = now(), updated_at = now() WHERE id = ?",
            [exp_id],
        )
    else:
        con.execute("UPDATE experiment SET exported_at = now() WHERE id = ?", [exp_id])
    return d


def _num(v: str | None, col: str, line: int) -> float:
    if v is None or str(v).strip() == "":
        return 0.0
    try:
        x = float(str(v).replace(",", ""))
    except ValueError as e:
        raise ValueError(f"dòng {line}: cột {col} không phải số: {v!r}") from e
    if x < 0:
        raise ValueError(f"dòng {line}: cột {col} âm: {v!r}")
    return x


def import_results(con, cfg, csv_path: Path) -> ImportReport:
    p = Path(csv_path)
    raw = p.read_bytes()
    rep = ImportReport(str(p), hashlib.sha256(raw).hexdigest()[:16])
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(text.splitlines())
    cols = [c.strip().lower() for c in (reader.fieldnames or [])]
    miss = [c for c in REQUIRED_COLS if c not in cols]
    if miss:
        raise ValueError(f"file kết quả thiếu cột: {', '.join(miss)} (cần {', '.join(REQUIRED_COLS)})")
    agg: dict[tuple[str, str, date], list[float]] = {}
    arms_of: dict[str, set[str]] = {}
    for i, r in enumerate(reader, start=2):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        eid, arm = r["experiment_id"], r["arm"].upper()
        if eid not in arms_of:
            try:
                e = _get(con, eid)
            except KeyError:
                raise ValueError(f"dòng {i}: không có thí nghiệm {eid!r}") from None
            _refuse_ua(e)
            arms_of[eid] = {a["arm"] for a in e["arms"] or []}
        if arm not in arms_of[eid]:
            raise ValueError(
                f"dòng {i}: arm lạ {r['arm']!r} cho {eid} (có: {', '.join(sorted(arms_of[eid]))})"
            )
        try:
            d = date.fromisoformat(r["date"]) if r.get("date") else NO_DATE
        except ValueError:
            raise ValueError(f"dòng {i}: ngày sai định dạng YYYY-MM-DD: {r['date']!r}") from None
        vals = [_num(r.get(c), c, i) for c in ("impressions", "clicks", "installs", "spend")]
        cur = agg.setdefault((eid, arm, d), [0.0, 0.0, 0.0, 0.0])
        for j, v in enumerate(vals):
            cur[j] += v
        rep.n_rows += 1
    # Một (thí nghiệm, arm) chỉ giữ MỘT dạng số liệu: tổng (không ngày) HOẶC theo ngày. Trộn hai dạng thì cộng
    # đôi ⇒ trong cùng file thì từ chối; giữa các lần nhập thì dạng mới thay dạng cũ (báo trong `notes`).
    forms: dict[tuple[str, str], set[bool]] = {}
    for eid, arm, d in agg:
        forms.setdefault((eid, arm), set()).add(d == NO_DATE)
    mixed = sorted(k for k, v in forms.items() if len(v) > 1)
    if mixed:
        eid, arm = mixed[0]
        raise ValueError(
            f"{eid} arm {arm}: file vừa có dòng có ngày vừa có dòng không ngày ⇒ sẽ cộng đôi; "
            "điền cột date cho mọi dòng hoặc bỏ hẳn cột date"
        )
    con.execute("BEGIN")
    try:
        for (eid, arm), v in sorted(forms.items()):
            undated = v == {True}
            op = "<>" if undated else "="
            n = con.execute(
                f"SELECT count(*) FROM experiment_result WHERE experiment_id = ? AND arm = ? AND date {op} ?",
                [eid, arm, NO_DATE],
            ).fetchone()[0]
            if n:
                con.execute(
                    f"DELETE FROM experiment_result WHERE experiment_id = ? AND arm = ? AND date {op} ?",
                    [eid, arm, NO_DATE],
                )
                old, new = ("theo ngày", "tổng") if undated else ("tổng", "theo ngày")
                rep.notes.append(f"{eid} arm {arm}: thay {n} dòng {old} cũ bằng số {new} (tránh đếm đôi)")
        for (eid, arm, d), (imps, clicks, inst, spend) in sorted(agg.items()):
            con.execute(
                "INSERT OR REPLACE INTO experiment_result (experiment_id, arm, date, impressions, clicks, "
                "installs, spend, source_sha, imported_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, now())",
                [eid, arm, d, int(imps), int(clicks), inst, spend, rep.sha],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    rep.experiments = sorted(arms_of)
    for eid in rep.experiments:
        rep.statuses[eid] = recompute(con, cfg, eid)["status"]
    return rep


def recompute(con, cfg, exp_id: str) -> dict:
    c = cfg.causal
    e = _get(con, exp_id)
    _refuse_ua(e)
    num = "clicks" if e["metric"] == "ctr" else "installs"
    tot = {
        r[0]: {
            "impressions": int(r[1] or 0),
            "clicks": int(r[2] or 0),
            "installs": float(r[3] or 0),
            "spend": float(r[4] or 0),
        }  # fmt: skip
        for r in con.execute(
            "SELECT arm, sum(impressions), sum(clicks), sum(installs), sum(spend) FROM experiment_result "
            "WHERE experiment_id = ? GROUP BY arm",
            [exp_id],
        ).fetchall()
    }
    if not all(tot.get(a, {}).get("impressions", 0) > 0 for a in ARMS):
        result = {"arms": tot, "note": "chưa đủ kết quả cho cả hai arm"}
        status = e["status"]
    else:
        cmp = bayes.compare(tot["A"][num], tot["A"]["impressions"], tot["B"][num], tot["B"]["impressions"],
                            a=c.prior_a, b=c.prior_b, draws=c.mc_draws, seed=c.seed)  # fmt: skip
        delta = float(e["delta"] or 0) or 1.0
        lift = cmp["lift_log"]
        status = bayes.decide(cmp["p_b_beats_a"], tot["A"]["impressions"], tot["B"]["impressions"],
                              prob=c.prob_decide, min_imps=c.min_exp_impressions)  # fmt: skip
        p = cmp["p_b_beats_a"]
        verdict = (
            ("B tốt hơn A" if p >= c.prob_decide else "A tốt hơn B")
            if status == "decided"
            else "chưa kết luận"
        )
        result = {"arms": tot, "metric": e["metric"], "p_b_beats_a": p, "lift_log": lift,
                  "rate_a": cmp["rate_a"], "rate_b": cmp["rate_b"],
                  "beta": {"mu": lift["mean"] / delta, "sd": lift["sd"] / abs(delta)}, "delta": delta,
                  "verdict": verdict}  # fmt: skip
    con.execute(
        "UPDATE experiment SET result = ?, status = ?, updated_at = now() WHERE id = ?",
        [json.dumps(result, ensure_ascii=False), status, exp_id],
    )
    update_posterior(con, cfg, e["genre"], e["axis"], e["metric"])
    return {"status": status, "result": result}


def update_posterior(con, cfg, genre: str, axis: str, metric: str) -> dict | None:
    """Tính LẠI posterior (dòng, trục, chỉ số) từ prior DML nới τ (hoặc N(0,1)) + các A/B có kết quả."""
    eff = latest_effect(con, genre, axis, metric)
    prior_mu, prior_sd = dml_prior(eff, cfg) if eff else (0.0, 1.0)
    obs, src = [], []
    for eid, res in con.execute(
        "SELECT id, result FROM experiment "
        "WHERE genre = ? AND axis = ? AND metric = ? AND result IS NOT NULL "
        # thí nghiệm UA (P11) không thuộc trục creative
        "AND coalesce(type, '') NOT LIKE 'ua\\_%' ESCAPE '\\' "
        "ORDER BY id",
        [genre, axis, metric],
    ).fetchall():
        beta = (json.loads(res) or {}).get("beta")
        if beta and beta.get("sd"):
            obs.append((float(beta["mu"]), float(beta["sd"])))
            src.append(eid)
    if not obs:
        return None
    mu, sd = bayes.combine(prior_mu, prior_sd, obs)
    con.execute(
        "INSERT OR REPLACE INTO causal_posterior (genre, axis, metric, mu, sd, prior_mu, prior_sd, n_exp, "
        "sources, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, now())",
        [genre, axis, metric, mu, sd, prior_mu, prior_sd, len(obs), json.dumps(src)],
    )
    return {"mu": mu, "sd": sd, "n_exp": len(obs)}


def show(con, exp_id: str) -> dict:
    e = _get(con, exp_id)
    post = con.execute(
        "SELECT mu, sd, prior_mu, prior_sd, n_exp FROM causal_posterior "
        "WHERE genre = ? AND axis = ? AND metric = ?",
        [e["genre"], e["axis"], e["metric"]],
    ).fetchone()
    e["posterior"] = (
        dict(zip(("mu", "sd", "prior_mu", "prior_sd", "n_exp"), post, strict=True)) if post else None
    )
    return e


def list_experiments(con) -> list[dict]:
    rows = con.execute(
        "SELECT id, network, axis, genre, metric, status, created_at, "
        "json_extract(result, '$.p_b_beats_a')::DOUBLE FROM experiment ORDER BY created_at DESC, id"
    ).fetchall()
    keys = ("id", "network", "axis", "genre", "metric", "status", "created_at", "p_b_beats_a")
    return [dict(zip(keys, r, strict=True)) for r in rows]
