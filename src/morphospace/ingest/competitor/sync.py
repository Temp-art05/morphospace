"""Ghi creative đối thủ vào kho: upsert `competitor_ad`, tải file ngay, con trỏ tăng dần, khung quan sát.

- Con trỏ `sync_state(network=<nguồn>, account_id=<khoá truy vấn>, stream='ads')` = ngày `until` lần trước;
  lần sau kéo từ `con trỏ − lookback_days` (ad còn chạy cập nhật `last_seen`).
- Upsert theo `(source, ext_id)`: `first_seen = least`, `last_seen = greatest`, `is_active` mới nhất;
  `start_known` theo bản ghi cho ra `first_seen` nhỏ nhất.
- Nguồn có `refresh_active = True` (Meta, TikTok: lọc theo ngày bắt đầu/đăng, không theo ngày chạy cuối):
  khung kéo lùi về `min(first_seen)` của các ad còn chạy của cùng khoá truy vấn (`raw._query`) để làm mới
  `is_active`/`last_seen`; ad đang chạy nằm trong khung mà không còn được trả về ⇒ `is_active=false`
  (giữ `last_seen` = lần cuối thấy chạy) ⇒ longevity ghi nhận sự kiện dừng.
- `competitor_observation` ghi khung [since, until] của mỗi lần kéo — cơ sở kiểm duyệt hai đầu (longevity).
- Creative tải về qua `Downloader(source="competitor")`; trùng sha với creative của mình ⇒ giữ `source` cũ.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb

from morphospace.disk import DiskFullError
from morphospace.ingest.assets import Downloader
from morphospace.ingest.competitor.base import CompetitorAd, CompetitorSource, strip_secrets
from morphospace.ingest.sync import _log_error, _set_state, _state

STREAM = "ads"


@dataclass
class CompetitorReport:
    source: str
    queries: list[str] = field(default_factory=list)
    ads: int = 0
    new_ads: int = 0
    assets_stored: int = 0
    metadata_only: int = 0
    since: date | None = None
    until: date | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def upsert_ad(
    con: duckdb.DuckDBPyConnection, ad: CompetitorAd, creative_id: str | None, query: str | None = None
) -> bool:
    """Ghi/gộp một ad (`query` = khoá truy vấn đã trả ad, lưu ở `raw._query`). Trả True nếu là ad mới."""
    raw = {**ad.raw, "_query": query} if query else ad.raw
    new = not con.execute(
        "SELECT 1 FROM competitor_ad WHERE source=? AND ext_id=?", [ad.source, ad.ext_id]
    ).fetchone()
    con.execute(
        """
        INSERT INTO competitor_ad (source, ext_id, advertiser, app_store_id, creative_id, first_seen,
            last_seen, regions, est_reach, raw, ad_format, app_name, platform, media_ref, is_active,
            start_known, pulled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now())
        ON CONFLICT DO UPDATE SET
            advertiser = coalesce(excluded.advertiser, competitor_ad.advertiser),
            app_store_id = coalesce(excluded.app_store_id, competitor_ad.app_store_id),
            creative_id = coalesce(competitor_ad.creative_id, excluded.creative_id),
            first_seen = CASE WHEN competitor_ad.first_seen IS NULL THEN excluded.first_seen
                              WHEN excluded.first_seen IS NULL THEN competitor_ad.first_seen
                              ELSE least(competitor_ad.first_seen, excluded.first_seen) END,
            last_seen = CASE WHEN competitor_ad.last_seen IS NULL THEN excluded.last_seen
                             WHEN excluded.last_seen IS NULL THEN competitor_ad.last_seen
                             ELSE greatest(competitor_ad.last_seen, excluded.last_seen) END,
            regions = CASE WHEN len(excluded.regions) > 0
                           THEN list_sort(list_distinct(list_concat(competitor_ad.regions, excluded.regions)))
                           ELSE competitor_ad.regions END,
            est_reach = coalesce(excluded.est_reach, competitor_ad.est_reach),
            raw = excluded.raw,
            ad_format = CASE WHEN excluded.ad_format = 'unknown' THEN competitor_ad.ad_format
                             ELSE excluded.ad_format END,
            app_name = coalesce(excluded.app_name, competitor_ad.app_name),
            platform = coalesce(excluded.platform, competitor_ad.platform),
            media_ref = coalesce(excluded.media_ref, competitor_ad.media_ref),
            is_active = coalesce(excluded.is_active, competitor_ad.is_active),
            start_known = CASE WHEN competitor_ad.first_seen IS NULL THEN excluded.start_known
                               WHEN excluded.first_seen IS NULL THEN competitor_ad.start_known
                               WHEN excluded.first_seen < competitor_ad.first_seen THEN excluded.start_known
                               WHEN excluded.first_seen > competitor_ad.first_seen
                                   THEN competitor_ad.start_known
                               ELSE competitor_ad.start_known OR excluded.start_known END,
            pulled_at = now()
        """,
        [
            ad.source, ad.ext_id, ad.advertiser, ad.app_store_id, creative_id, ad.first_seen, ad.last_seen,
            sorted(set(ad.regions)), ad.est_reach, json.dumps(raw, default=str, ensure_ascii=False),
            ad.ad_format, ad.app_name, ad.platform, strip_secrets(ad.media_ref), ad.is_active, ad.start_known,
        ],
    )  # fmt: skip
    return new


def record_observation(con, source: str, query: str, start: date, end: date, n_ads: int) -> None:
    con.execute(
        "INSERT INTO competitor_observation (source, query_key, window_start, window_end, n_ads) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT DO UPDATE SET n_ads = excluded.n_ads, pulled_at = now()",
        [source, query, start, end, n_ads],
    )


def store_ad(
    con,
    ad: CompetitorAd,
    downloader: Downloader | None,
    rep: CompetitorReport,
    *,
    assets: bool = True,
    query: str | None = None,
) -> None:
    """Tải file (nếu có) rồi upsert ad; lỗi tải từng file ⇒ `ingest_error`, ad vẫn ghi metadata."""
    cid = None
    if assets and downloader is not None:
        for a in ad.assets:
            try:
                got = downloader.fetch(a)
            except DiskFullError:
                raise
            except Exception as e:  # một file lỗi không chặn cả lô
                _log_error(con, ad.source, STREAM, a.ext_asset_id, str(e)[:1000])
                rep.errors.append(f"{ad.source} {ad.ext_id}: tải {a.ext_asset_id} lỗi: {e}")
                continue
            if got:
                rep.assets_stored += 1
                cid = cid or got
    if cid is None:
        rep.metadata_only += 1
    rep.ads += 1
    rep.new_ads += upsert_ad(con, ad, cid, query)


def window_since(con, source: str, query: str, lookback_days: int, window_days: int, until: date,
                 since: date | None, full: bool) -> date:  # fmt: skip
    cur = None if full else _state(con, source, query, STREAM)
    if cur:
        back = date.fromisoformat(cur) - timedelta(days=lookback_days)
        return max(since, back) if since else back
    return since or until - timedelta(days=window_days)


def _active_min(con, source: str, query: str) -> date | None:
    """Ngày bắt đầu sớm nhất của các ad còn chạy mà khoá truy vấn này đã trả (để kéo lại, làm mới)."""
    r = con.execute(
        "SELECT min(first_seen) FROM competitor_ad WHERE source = ? AND is_active "
        "AND json_extract_string(raw, '$._query') = ?",
        [source, query],
    ).fetchone()
    return r[0] if r else None


def _mark_stopped(con, source: str, query: str, start: date, until: date, seen: list[str]) -> None:
    """Ad còn chạy, bắt đầu trong khung vừa kéo, nhưng không còn được trả về ⇒ đã dừng."""
    con.execute(
        "UPDATE competitor_ad SET is_active = false, pulled_at = now() "
        "WHERE source = ? AND is_active AND json_extract_string(raw, '$._query') = ? "
        "AND first_seen BETWEEN ? AND ? AND NOT list_contains(?::VARCHAR[], ext_id)",
        [source, query, start, until, seen],
    )


def _fail(con, name: str, q: str, rep: CompetitorReport, e: Exception, *, rollback: bool) -> None:
    if rollback:
        con.execute("ROLLBACK")
    rep.errors.append(f"{name} [{q}]: {type(e).__name__}: {e}")
    _set_state(con, name, q, STREAM, None, "error", 0)
    _log_error(con, name, STREAM, q, str(e)[:1000])


def run_competitor_sync(
    con: duckdb.DuckDBPyConnection,
    source: CompetitorSource,
    downloader: Downloader | None,
    *,
    lookback_days: int = 3,
    window_days: int = 180,
    since: date | None = None,
    until: date | None = None,
    queries: Iterable[str] | None = None,
    full: bool = False,
    dry_run: bool = False,
    assets: bool = True,
) -> CompetitorReport:
    until = until or date.today()
    rep = CompetitorReport(source.name, until=until)
    rep.queries = list(queries) if queries else list(source.queries())
    refresh = bool(getattr(source, "refresh_active", False))
    for q in rep.queries:
        start = window_since(con, source.name, q, lookback_days, window_days, until, since, full)
        if refresh and (amin := _active_min(con, source.name, q)) is not None and amin < start:
            start = amin
        rep.since = min(rep.since or start, start)
        if dry_run:
            # nguồn tính tiền (BigQuery) chỉ ước lượng, không chạy truy vấn thật
            if (est := getattr(source, "estimate", None)) is not None:
                rep.warnings.append(est(q, start, until))
            else:
                rep.ads += sum(1 for _ in source.pull(q, start, until))
            continue
        try:
            # kéo hết TRƯỚC transaction: chi phí API (`budget.charge`) đã ghi không bị rollback
            # khi ghi kho lỗi
            ads = list(source.pull(q, start, until))
        except DiskFullError:
            raise
        except Exception as e:
            _fail(con, source.name, q, rep, e, rollback=False)
            continue
        con.execute("BEGIN")
        try:
            n0 = rep.ads
            for ad in ads:
                store_ad(con, ad, downloader, rep, assets=assets, query=q)
            if refresh:
                _mark_stopped(con, source.name, q, start, until, [a.ext_id for a in ads])
            record_observation(con, source.name, q, start, until, rep.ads - n0)
            _set_state(con, source.name, q, STREAM, until.isoformat(), "ok", rep.ads - n0)
            con.execute("COMMIT")
        except DiskFullError:
            con.execute("ROLLBACK")
            raise
        except Exception as e:
            _fail(con, source.name, q, rep, e, rollback=True)
    if downloader is not None:
        rep.warnings.extend(downloader.warnings)
    return rep
