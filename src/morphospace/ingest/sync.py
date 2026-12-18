"""Đồng bộ một connector vào kho: entities → metrics → assets, tăng dần, chạy lại không trùng.

- Mỗi stream ghi trong một transaction cùng với `sync_state` của nó: lỗi ⇒ rollback stream đó,
  con trỏ không tiến,
  ghi `ingest_error`, các stream khác vẫn chạy.
- Metric: cửa sổ `date_from = max(since, cursor - lookback)`; upsert ghi đè (mạng sửa số liệu gần ngày).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb

from morphospace.config import Ingest
from morphospace.ingest.assets import Downloader
from morphospace.ingest.base import Connector, Entity, MetricRow

METRIC_COLS = [
    "spend", "impressions", "clicks", "installs", "video_p25", "video_p50", "video_p75", "video_p100",
    "hold_2s", "revenue_d0", "revenue_d7",
]  # fmt: skip


@dataclass
class SyncReport:
    network: str
    accounts: list[str] = field(default_factory=list)
    entities: int = 0
    metrics: int = 0
    assets_seen: int = 0
    assets_stored: int = 0
    youtube: int = 0
    date_from: date | None = None
    date_to: date | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _state(con, network: str, account: str, stream: str) -> str | None:
    r = con.execute(
        "SELECT cursor FROM sync_state WHERE network=? AND account_id=? AND stream=?",
        [network, account, stream],
    ).fetchone()
    return r[0] if r else None


def _set_state(con, network, account, stream, cursor, status, rows) -> None:
    """Ghi trạng thái; `cursor=None` giữ con trỏ cũ (khi lỗi)."""
    con.execute(
        "INSERT INTO sync_state VALUES (?, ?, ?, ?, now(), ?, ?) ON CONFLICT DO UPDATE SET "
        "cursor=coalesce(excluded.cursor, sync_state.cursor), last_run=now(), "
        "last_status=excluded.last_status, "
        "rows_last=excluded.rows_last",
        [network, account, stream, cursor, status, rows],
    )


def _upsert_entity(con, e: Entity) -> None:
    raw = json.dumps(e.raw, default=str) if e.raw is not None else None
    if e.kind == "creative_set":
        con.execute(
            "INSERT INTO creative_set (network, ext_id, name, app_id, raw) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT DO UPDATE SET name=excluded.name, "
            "app_id=coalesce(excluded.app_id, creative_set.app_id), "
            "raw=excluded.raw, last_seen=now()",
            [e.network, e.ext_id, e.name, e.app_id, raw],
        )
        return
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id, name, status, objective, raw) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO UPDATE SET parent_ext_id=excluded.parent_ext_id, "
        "app_id=coalesce(excluded.app_id, ad_entity.app_id), name=excluded.name, status=excluded.status, "
        "objective=excluded.objective, raw=excluded.raw, last_seen=now()",
        [e.network, e.kind, e.ext_id, e.parent_ext_id, e.app_id, e.name, e.status, e.objective, raw],
    )


def upsert_metric(con, m: MetricRow) -> None:
    vals = [getattr(m, c) for c in METRIC_COLS]
    extra = json.dumps(m.extra, default=str) if m.extra else None
    sets = ", ".join(f"{c}=excluded.{c}" for c in METRIC_COLS)
    con.execute(
        f"INSERT INTO metric_daily (date, network, ad_ext_id, geo, {', '.join(METRIC_COLS)}, extra) "
        f"VALUES (?, ?, ?, ?, {', '.join('?' * len(METRIC_COLS))}, ?) "
        f"ON CONFLICT DO UPDATE SET {sets}, extra=excluded.extra",
        [m.date, m.network, m.ad_ext_id, m.geo or "ALL", *vals, extra],
    )


def link_metrics(con, network: str) -> None:
    """Gán metric_daily.creative_id khi ad gắn đúng một creative (ad nhiều file ⇒ NULL, xem asset_link)."""
    con.execute(
        """
        UPDATE metric_daily SET creative_id = l.cid
        FROM (SELECT ad_ext_id, min(creative_id) AS cid FROM asset_link
              WHERE network = ? AND ad_ext_id <> '' GROUP BY ad_ext_id
              HAVING count(DISTINCT creative_id) = 1) l
        WHERE metric_daily.network = ? AND metric_daily.ad_ext_id = l.ad_ext_id
          AND metric_daily.creative_id IS DISTINCT FROM l.cid
        """,
        [network, network],
    )


def _log_error(con, network: str, stream: str, ref: str, msg: str) -> None:
    con.execute(
        "INSERT INTO ingest_error (network, stream, ref, message) VALUES (?, ?, ?, ?)",
        [network, stream, ref, msg],
    )


def metric_window(
    con, network: str, account: str, cfg: Ingest, since: date | None, today: date, full: bool = False
) -> date:
    cur = None if full else _state(con, network, account, "metrics")
    if cur:
        back = date.fromisoformat(cur) - timedelta(days=cfg.lookback_days)
        return max(since, back) if since else back
    return since or today - timedelta(days=cfg.default_since_days)


def run_sync(
    con: duckdb.DuckDBPyConnection,
    connector: Connector,
    downloader: Downloader | None,
    *,
    cfg: Ingest,
    since: date | None = None,
    until: date | None = None,
    today: date | None = None,
    account: str | None = None,
    dry_run: bool = False,
    assets: bool = True,
    full: bool = False,
) -> SyncReport:
    today = today or date.today()
    until = until or today
    net = connector.network
    rep = SyncReport(net)
    rep.accounts = [account] if account else list(connector.accounts())
    for acc in rep.accounts:
        _sync_entities(con, connector, acc, rep, today, dry_run)
        _sync_metrics(con, connector, acc, rep, cfg, since, until, today, dry_run, full)
        if assets and (downloader is not None or dry_run):
            _sync_assets(con, connector, downloader, acc, rep, today, dry_run)
    if not dry_run:
        link_metrics(con, net)
    if downloader is not None:
        rep.warnings.extend(downloader.warnings)
    return rep


def _fail(con, net, acc, stream, rep, e: Exception) -> None:
    con.execute("ROLLBACK")
    msg = f"{stream} [{acc}]: {type(e).__name__}: {e}"
    rep.errors.append(msg)
    _set_state(con, net, acc, stream, None, "error", 0)
    _log_error(con, net, stream, acc, str(e)[:1000])


def _sync_entities(con, connector, acc, rep, today, dry_run) -> None:
    net = connector.network
    cur = _state(con, net, acc, "entities")
    since = date.fromisoformat(cur[:10]) if cur else None
    if dry_run:
        rep.entities += sum(1 for _ in connector.pull_entities(acc, since))
        return
    con.execute("BEGIN")
    try:
        n = 0
        for e in connector.pull_entities(acc, since):
            _upsert_entity(con, e)
            n += 1
        _set_state(con, net, acc, "entities", today.isoformat(), "ok", n)
        con.execute("COMMIT")
        rep.entities += n
    except Exception as e:
        _fail(con, net, acc, "entities", rep, e)


def _sync_metrics(con, connector, acc, rep, cfg, since, until, today, dry_run, full) -> None:
    net = connector.network
    date_from = metric_window(con, net, acc, cfg, since, today, full)
    rep.date_from = min(rep.date_from or date_from, date_from)
    rep.date_to = until
    if date_from > until:
        return
    if dry_run:
        rep.metrics += sum(1 for _ in connector.pull_metrics(acc, date_from, until))
        return
    con.execute("BEGIN")
    try:
        n = 0
        for m in connector.pull_metrics(acc, date_from, until):
            upsert_metric(con, m)
            n += 1
        _set_state(con, net, acc, "metrics", until.isoformat(), "ok", n)
        con.execute("COMMIT")
        rep.metrics += n
    except Exception as e:
        _fail(con, net, acc, "metrics", rep, e)


def _sync_assets(con, connector, downloader, acc, rep, today, dry_run) -> None:
    net = connector.network
    if dry_run:
        rep.assets_seen += sum(1 for _ in connector.pull_assets(acc))
        return
    n = stored = yt = 0
    try:
        for a in connector.pull_assets(acc):
            n += 1
            try:
                cid = downloader.fetch(a)
            except Exception as e:  # một file lỗi không chặn cả lô; DiskFullError thì dừng hẳn
                from morphospace.disk import DiskFullError

                if isinstance(e, DiskFullError):
                    raise
                _log_error(con, net, "assets", a.ext_asset_id, str(e)[:1000])
                rep.errors.append(f"assets [{acc}] {a.ext_asset_id}: {e}")
                continue
            if a.kind == "youtube":
                yt += 1
            elif cid:
                stored += 1
        _set_state(con, net, acc, "assets", today.isoformat(), "ok", n)
    except Exception as e:
        rep.errors.append(f"assets [{acc}]: {type(e).__name__}: {e}")
        _set_state(con, net, acc, "assets", None, "error", n)
        _log_error(con, net, "assets", acc, str(e)[:1000])
    rep.assets_seen += n
    rep.assets_stored += stored
    rep.youtube += yt
