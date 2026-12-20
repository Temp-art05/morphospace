"""10 bước của quy trình một nút (P14). Mỗi bước GỌI LẠI hàm của phase tương ứng; lọc theo app ở lớp này
(không
đổi chữ ký hàm cũ). Lỗi kiểu "thiếu dữ liệu / thiếu key / thiếu extra" ⇒ `Skip` (bước `skipped` kèm lý do).
"""

from __future__ import annotations

from datetime import date, timedelta

from morphospace.pipeline.run_app import Skip, Step, StepCtx, StepResult

CREATIVE_APP_SQL = """
    SELECT DISTINCT l.creative_id FROM asset_link l
    LEFT JOIN ad_entity a1 ON a1.network = l.network AND a1.ext_id = l.ad_ext_id AND a1.kind = 'ad'
    LEFT JOIN ad_entity a2 ON a2.network = l.network AND a2.ext_id = a1.parent_ext_id
    LEFT JOIN ad_entity a3 ON a3.network = l.network AND a3.ext_id = a2.parent_ext_id
    LEFT JOIN app_alias al ON al.source = l.network AND al.ext_app_id = coalesce(a1.app_id, a2.app_id,
        a3.app_id)
    WHERE coalesce(al.app_id, a1.app_id, a2.app_id, a3.app_id) = ?
"""


def own_creatives(con, app_id: str) -> list[str]:
    return sorted(r[0] for r in con.execute(CREATIVE_APP_SQL, [app_id]).fetchall() if r[0])


def competitor_creatives(con, competitors: list[dict]) -> list[str]:
    """Creative của đối thủ đã chọn: quảng cáo khớp trong `competitor_ad` + creative của đối thủ là app trong
    kho.
    """
    from morphospace.pipeline.coldstart import competitor_ads

    df = competitor_ads(con, competitors)
    out = set(df["creative_id"].dropna().tolist()) if len(df) else set()
    known = {r[0] for r in con.execute("SELECT id FROM app").fetchall()}
    for c in competitors:
        if c["cand_key"] in known:
            out |= set(own_creatives(con, c["cand_key"]))
    return sorted(out)


# ① Thu thập ------------------------------------------------------------------------------------------------


def step_ingest(ctx: StepCtx) -> StepResult:
    from morphospace.ingest import registry as own_reg
    from morphospace.ingest.base import MissingCredentials

    con, cfg = ctx.con, ctx.cfg
    owned = bool(
        con.execute("SELECT coalesce(owned, false) FROM app WHERE id = ?", [ctx.app_id]).fetchone()[0]
    )
    out: dict = {"own_networks": [], "competitor_sources": [], "notes": []}
    if owned:
        from morphospace.ingest.assets import Downloader
        from morphospace.ingest.sync import run_sync
        from morphospace.store.media import MediaStore

        for net in own_reg.CONNECTORS:
            try:
                conn = own_reg.build(net, max_retries=cfg.ingest.http_max_retries)
            except MissingCredentials:
                continue
            dl = Downloader(con, MediaStore(cfg.media_dir, cfg.min_free_gb), transport=own_reg.TEST_TRANSPORT)
            try:
                rep = run_sync(con, conn, dl, cfg=cfg.ingest)
            finally:
                dl.close()
            out["own_networks"].append({"network": net, "errors": len(getattr(rep, "errors", []) or [])})
        if not out["own_networks"]:
            out["notes"].append(
                "app của mình nhưng chưa có key mạng quảng cáo nào (R-1…R-6): dùng số liệu sẵn có"
            )
    else:
        out["notes"].append("không phải app của mình: không kéo số liệu riêng")
    advs = sorted({c["advertiser"] for c in ctx.competitors if c.get("advertiser")})
    if advs:
        from morphospace.ingest.competitor import registry as comp_reg
        from morphospace.ingest.competitor.sync import run_competitor_sync

        try:
            src = comp_reg.build("meta_library", cfg)
        except MissingCredentials as e:
            out["notes"].append(f"không kéo Ad Library cho đối thủ đã chọn: {e} (R-9)")
        else:
            rep = run_competitor_sync(
                con,
                src,
                None,
                lookback_days=cfg.competitor.lookback_days,
                window_days=cfg.competitor.window_days,
                queries=[f"q:{a}" for a in advs],
                assets=False,
            )
            out["competitor_sources"].append(
                {"source": "meta_library", "queries": len(advs), "ads": getattr(rep, "ads", None)}
            )
    out["own_creatives"] = len(own_creatives(con, ctx.app_id))
    out["competitor_creatives"] = len(competitor_creatives(con, ctx.competitors))
    if not out["own_networks"] and not out["competitor_sources"]:
        return StepResult("skipped", out, reason="; ".join(out["notes"]) or "không có nguồn mới để kéo")
    return StepResult("done", out)


# ② Nhận thức -----------------------------------------------------------------------------------------------


def step_perceive(ctx: StepCtx) -> StepResult:
    from morphospace.perceive.pipeline import run_pipeline

    ids = sorted(
        set(own_creatives(ctx.con, ctx.app_id)) | set(competitor_creatives(ctx.con, ctx.competitors))
    )
    if not ids:
        raise Skip("chưa có creative của app hay của đối thủ đã chọn để nhận thức")
    s = run_pipeline(ctx.con, ctx.cfg, creative_ids=ids)
    return StepResult(
        "done",
        {
            "n_creatives": len(ids),
            "ran": s.ran,
            "cached": s.cached,
            "failed": s.failed,
            "unavailable": s.unavailable,
        },
    )


# ③ Không gian ----------------------------------------------------------------------------------------------


def step_space(ctx: StepCtx) -> StepResult:
    from morphospace.space import store as space_store

    vdb = ctx.vdb()
    sp = space_store.current_space(ctx.con)
    try:
        if sp is None:
            r = space_store.build(ctx.cfg, ctx.con, vdb)
            return StepResult("done", {"space_id": r.space_id, "built": True, "n": r.n})
        ids = sorted(
            set(own_creatives(ctx.con, ctx.app_id)) | set(competitor_creatives(ctx.con, ctx.competitors))
        )
        on_map = {
            r[0]
            for r in ctx.con.execute(
                "SELECT creative_id FROM space_point WHERE space_id = ?", [sp["id"]]
            ).fetchall()
        }
        missing = [c for c in ids if c not in on_map]
        if not missing:
            return StepResult(
                "done", {"space_id": sp["id"], "built": False, "n_added": 0, "on_map": len(ids)}
            )
        r = space_store.add(ctx.cfg, ctx.con, vdb)
    except (space_store.NoVectors, space_store.NoSpace) as e:
        raise Skip(str(e)) from e
    return StepResult("done", {"space_id": r.space_id, "built": False, "n_added": r.n_added})


# ④ Nhãn & dự báo -------------------------------------------------------------------------------------------


def step_label(ctx: StepCtx) -> StepResult:
    from morphospace.label import rules
    from morphospace.predict import train as T

    lab = rules.build(ctx.con, ctx.cfg.label)
    out = {"label_run": lab.run_id, "n_labels": lab.n_labels, "n_win": lab.n_win}
    if not lab.n_labels:
        return StepResult("skipped", out, reason="chưa đủ số liệu để gắn nhãn thắng/thua (label v1)")
    vdb = ctx.vdb()
    root = (ctx.profile.get("genre_path") or "").split("/")[0] or None
    try:
        tr = T.train(ctx.cfg, ctx.con, vdb, genre_prefix=None if ctx.cold_start else root)
    except T.NoLabels as e:
        return StepResult("skipped", out, reason=str(e))
    sc = T.score(ctx.cfg, ctx.con, vdb, run_id=tr.run_id)
    out.update(predict_run=tr.run_id, metrics=tr.metrics, n_scored=sc.n_scored)
    return StepResult("done", out)


# ⑤ Đối thủ -------------------------------------------------------------------------------------------------


def step_competitor(ctx: StepCtx) -> StepResult:
    from morphospace.label import longevity

    rep = longevity.compute(ctx.con, ctx.cfg)
    ids = competitor_creatives(ctx.con, ctx.competitors)
    out = {
        "n_longevity": rep.n,
        "n_event": rep.n_event,
        "selected": [c["cand_key"] for c in ctx.competitors],
        "selected_creatives": len(ids),
    }
    if not rep.n:
        return StepResult(
            "skipped", out, reason="chưa có quảng cáo đối thủ có ngày chạy (Ad Library/Diandian)"
        )
    return StepResult("done", out)


# ⑥ Động lực & sinh thái -------------------------------------------------------------------------------------


def step_dynamics(ctx: StepCtx) -> StepResult:
    from morphospace.ecology import model
    from morphospace.ecology.density import NoData
    from morphospace.pipeline.coldstart import coldstart

    cs = coldstart(ctx.con, ctx.cfg, ctx.app_id, ctx.profile.get("genre_path"), ctx.competitors)
    out = {"coldstart": cs, "ecology_run": None}
    latest = model.latest_fit_run(ctx.con)
    if latest is None:
        try:
            rep = model.run(ctx.cfg, ctx.con, ctx.vdb())
            out["ecology_run"] = rep.run_id
        except (NoData, LookupError, ValueError) as e:
            out["ecology_note"] = f"chưa khớp được mô hình sinh thái: {e}"
    else:
        out["ecology_run"] = latest[0]
    if out["ecology_run"] is None and cs["prior"] is None:
        return StepResult(
            "skipped", out, reason=out.get("ecology_note") or "chưa có hệ gen lẫn mô hình sinh thái"
        )
    return StepResult("done", out)


# ⑦ Nhân quả & thí nghiệm ------------------------------------------------------------------------------------


def step_causal(ctx: StepCtx) -> StepResult:
    """Chỉ đọc gợi ý cặp đối chứng / kết quả thí nghiệm có sẵn (không tự tạo thí nghiệm, D-5)."""

    def count(sql: str, args=()) -> int:
        try:
            return int(ctx.con.execute(sql, list(args)).fetchone()[0])
        except Exception:  # noqa: BLE001 — bảng tuỳ phase, thiếu thì coi như 0
            return 0

    out = {
        "suggestions": count("SELECT count(*) FROM causal_suggestion"),
        "experiments": count(
            "SELECT count(*) FROM experiment WHERE app_id = ? OR app_id IS NULL", [ctx.app_id]
        ),
        "results": count("SELECT count(*) FROM experiment_result"),
        "note": "kết luận nhân quả cần A/B test của nền tảng (D-5); chạy `ms causal suggest` / `ms exp …` "
        "riêng",
    }
    if not any(out[k] for k in ("suggestions", "experiments", "results")):
        return StepResult(
            "skipped", out, reason="chưa có gợi ý cặp hay kết quả thí nghiệm — mọi số là tương quan"
        )
    return StepResult("done", out)


# ⑧ Sinh & test --------------------------------------------------------------------------------------------


def _generate_estimate(ctx: StepCtx) -> float:
    g = ctx.cfg.generate
    return (g.brief_usd if g.brief_backend == "claude" else 0.0) * ctx.cfg.intake.n_concepts


def step_generate(ctx: StepCtx) -> StepResult:
    from morphospace.ecology.density import NoData
    from morphospace.generate import brief as B
    from morphospace.generate import image as I
    from morphospace.generate import voids as V

    n = ctx.cfg.intake.n_concepts
    vdb = ctx.vdb()
    try:
        rep = V.find(ctx.cfg, ctx.con, vdb, top_k=max(n * 2, n))
    except (NoData, LookupError) as e:
        raise Skip(str(e)) from e
    items = [v for v in rep.items if v.candidate_id]
    prior = ((ctx.outputs.get("dynamics") or {}).get("coldstart") or {}).get("prior") or {}
    dens = (((ctx.outputs.get("dynamics") or {}).get("coldstart") or {}).get("density") or {}).get(
        "clusters", {}
    )
    top = {int(c["cluster"]) for c in prior.get("top_clusters", [])}
    cl = {}
    if ctx.cold_start and (top or dens):
        sp = ctx.con.execute(
            "SELECT id FROM space_model WHERE is_current ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if sp:
            cl = dict(
                ctx.con.execute(
                    "SELECT creative_id, cluster FROM space_point WHERE space_id = ?", [sp[0]]
                ).fetchall()
            )

        def pref(v):  # cụm hệ gen ưa + đối thủ thưa lên trước, giữ thứ tự gốc trong cùng hạng
            c = cl.get(v.near_creative_id)
            level = (dens.get(str(c)) or {}).get("level")
            return (0 if c in top else 1, {"thưa": 0, None: 1, "vừa": 1, "đông": 2}.get(level, 1), v.rank)

        items.sort(key=pref)
    items = items[:n]
    if not items:
        raise Skip("không tìm được vùng trống nào (bản đồ/mô hình sinh thái quá thưa)")
    ids = [v.candidate_id for v in items]
    briefs = B.brief(ctx.cfg, ctx.con, vdb, candidate_ids=ids)
    drafts: list[dict] = []
    notes = []
    if ctx.cfg.generate.image_backend != "none":
        try:
            drafts = I.draft(ctx.cfg, ctx.con, vdb, candidate_ids=ids)
        except Exception as e:  # noqa: BLE001 — thiếu model/extra ảnh ⇒ chỉ brief, không chặn gói
            notes.append(f"không tạo được ảnh nháp ({type(e).__name__}: {e}) — gói chỉ có brief")
    out = {
        "void_run": rep.run_id,
        "fit_run": rep.fit_run,
        "week": rep.week,
        "candidate_ids": ids,
        "n_briefs": len(briefs),
        "n_drafts": len(drafts),
        "notes": notes + rep.warnings,
        "reordered_for_coldstart": bool(ctx.cold_start and (top or dens)),
    }
    return StepResult("done", out)


# ⑨ Ngân sách & geo ----------------------------------------------------------------------------------------


def coldstart_schedule(cfg, cpi: float, start: date) -> list[dict]:
    """Lịch test ≈ `test_budget_cpi_multiple` × CPI dự báo của geo top (P11 `phasing.schedule`)."""
    from morphospace.decide.phasing import PlanInput, schedule

    x = PlanInput(
        stage="test",
        target_cpi=cpi,
        cpi_obs=None,
        budget_now=None,
        spend_total=0.0,
        installs_total=0.0,
        results_7d=0.0,
        days_since_budget_change=None,
        curve=None,
    )
    return [{**r, "date": str(r["date"])} for r in schedule(x, cfg.decide, cfg.ua, start)]


def step_budget(ctx: StepCtx) -> StepResult:
    from morphospace.decide import allocate, geo, response

    con, cfg = ctx.con, ctx.cfg
    out: dict = {"geo_run": None, "curve_run": None, "alloc_run": None, "schedule": [], "notes": []}
    try:
        out["geo_run"] = geo.rank_geos(con, cfg, app=ctx.app_id, top=10)
    except (ValueError, LookupError) as e:
        out["notes"].append(f"chưa xếp hạng geo: {e}")
    if not ctx.cold_start:
        try:
            out["curve_run"] = response.fit_all(con, cfg, app=ctx.app_id)
            out["alloc_run"] = allocate.run(
                con,
                cfg.decide,
                cfg.ua,
                budget=cfg.intake.test_budget_usd,
                app=ctx.app_id,
                curve_run=out["curve_run"],
            )
        except (ValueError, LookupError) as e:
            out["notes"].append(f"chưa phân bổ ngân sách: {e}")
    top = None
    if out["geo_run"]:
        top = con.execute(
            "SELECT geo, cpi_mean, cpi_lo, cpi_hi FROM geo_forecast WHERE model_run_id = ? "
            "AND cpi_mean IS NOT NULL ORDER BY rank LIMIT 1",
            [out["geo_run"]],
        ).fetchone()
    if top:
        out["top_geo"] = {"geo": top[0], "cpi_mean": top[1], "cpi_lo": top[2], "cpi_hi": top[3]}
        out["test_budget_usd"] = round(cfg.decide.test_budget_cpi_multiple * float(top[1]), 2)
        out["schedule"] = coldstart_schedule(cfg, float(top[1]), date.today() + timedelta(days=1))
    if not any((out["geo_run"], out["alloc_run"])):
        return StepResult("skipped", out, reason="; ".join(out["notes"]) or "chưa có số liệu geo/campaign")
    return StepResult("done", out)


# ⑩ Quyết định -----------------------------------------------------------------------------------------------


def step_decide(ctx: StepCtx) -> StepResult:
    from morphospace.decide import board as Bd

    try:
        week = Bd.default_week(ctx.con)
        items = Bd.build_board(ctx.con, ctx.cfg, week)
    except (ValueError, LookupError) as e:
        raise Skip(f"chưa dựng được bảng quyết định: {e}") from e
    cands = set((ctx.outputs.get("generate") or {}).get("candidate_ids") or [])
    mine = [i for i in items if i.get("app_id") == ctx.app_id or i.get("target") in cands]
    out = {
        "week": str(week),
        "recommendation_ids": [i["id"] for i in mine],
        "n_all": len(items),
        "note": "chỉ gợi ý — người quyết và tự thao tác trên nền tảng (D-8)",
    }
    if not mine:
        return StepResult(
            "skipped", out, reason="bảng tuần chưa có gợi ý cho app này (cần số liệu chạy thật)"
        )
    return StepResult("done", out)


STEPS: list[Step] = [
    Step("ingest", 1, (), step_ingest, config_keys=("ingest", "competitor"), daily=True),
    Step("perceive", 2, ("ingest",), step_perceive, writes_media=True, config_keys=("perceive",)),
    Step("space", 3, ("perceive",), step_space, config_keys=("space",)),
    Step("label", 4, ("space",), step_label, config_keys=("label", "predict")),
    Step("competitor", 5, ("ingest",), step_competitor, config_keys=("competitor",)),
    Step("dynamics", 6, ("label", "competitor"), step_dynamics, config_keys=("dynamics", "ecology")),
    Step("causal", 7, ("label",), step_causal, config_keys=("causal",)),
    Step(
        "generate",
        8,
        ("dynamics", "space"),
        step_generate,
        costs_money=True,
        writes_media=True,
        estimate=_generate_estimate,
        config_keys=("generate", "intake"),
    ),
    Step("budget", 9, ("label",), step_budget, config_keys=("ua", "decide", "intake")),
    Step("decide", 10, ("generate", "budget", "causal"), step_decide, config_keys=("board", "alerts")),
]
