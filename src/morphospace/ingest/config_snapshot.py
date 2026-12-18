"""Chụp cấu hình campaign hằng ngày, log thay đổi và số theo geo (P10).

- `take_snapshot`: ghi `config_snapshot` cho một ngày (chạy lại cùng ngày ⇒ thay bằng bản mới, không trùng),
  so với snapshot gần nhất TRƯỚC ngày đó của cùng mạng × tài khoản ⇒ `change_event` (`source='diff'`).
- `sync_changes`: log chính thức của nền tảng (Meta activities, Google change_event) ⇒ `change_event`
  (`source='api'`), khoá `event_key` ⇒ chạy lại không trùng.
- `sync_geo_metrics`: upsert `campaign_geo_daily`.
Mỗi mạng × tài khoản × stream một transaction: lỗi ⇒ rollback stream đó, ghi `ingest_error`, mạng khác vẫn
chạy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

import duckdb

from morphospace.config import Ingest
from morphospace.ingest.base import ChangeEvent, ChangeLogSource, ConfigRow, ConfigSource, GeoMetricRow
from morphospace.ingest.sync import _log_error, _set_state, _state

# Các trường so giữa hai snapshot (thứ tự = thứ tự event sinh ra).
DIFF_FIELDS = (
    "budget", "budget_type", "bid_strategy", "bid_amount", "optimization_goal", "geos", "audience_type",
    "placements", "schedule", "status", "learning_status",
)  # fmt: skip
SET_FIELDS = {"geos", "placements"}
SNAP_COLS = [f.name for f in dataclasses.fields(ConfigRow)]
GEO_COLS = ["spend", "impressions", "clicks", "installs", "conversion_value", "currency"]
CHANGES_LOOKBACK_DAYS = 29  # Google change_event chỉ giữ 30 ngày


@dataclass
class SnapshotReport:
    network: str
    day: date
    accounts: list[str] = field(default_factory=list)
    rows: int = 0
    events: int = 0
    api_events: int = 0
    geo_rows: int = 0
    errors: list[str] = field(default_factory=list)


# ---- so sánh thuần -----------------------------------------------------------------------------------


def _as_dict(r: Any) -> dict:
    return dataclasses.asdict(r) if dataclasses.is_dataclass(r) else dict(r)


def _norm(name: str, v: Any) -> Any:
    if v is None:
        return None
    if name in SET_FIELDS:
        return tuple(sorted(str(x) for x in v)) if v else ()
    if name == "schedule":
        if isinstance(v, str):
            v = json.loads(v)
        return json.dumps(v, sort_keys=True, default=str) if v else None
    return v


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)
    return a == b


def fmt(v: Any) -> str | None:
    """Giá trị → chuỗi lưu trong `change_event.old/new` (list ⇒ JSON sắp xếp, số ⇒ gọn: 50.0 ⇒ '50')."""
    if v is None:
        return None
    if isinstance(v, tuple | list):
        return json.dumps(sorted(str(x) for x in v))
    if isinstance(v, float):
        return format(v, ".12g")
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True, default=str)
    return str(v)


def diff_snapshots(prev: Iterable[Any], cur: Iterable[Any], *, day: date) -> list[ChangeEvent]:
    """Khác biệt hai snapshot (ConfigRow hoặc dict dòng kho) ⇒ ChangeEvent `source='diff'`, lúc 00:00 `day`.

    Entity mới ⇒ `created`; có trước mà nay không thấy ⇒ `missing` (không suy là đã xoá).
    """
    when = datetime.combine(day, time())
    p = {(d["network"], d["level"], d["ext_id"]): d for d in map(_as_dict, prev)}
    c = {(d["network"], d["level"], d["ext_id"]): d for d in map(_as_dict, cur)}
    out: list[ChangeEvent] = []
    for key, now in c.items():
        net, level, ext = key
        before = p.get(key)
        if before is None:
            if p:  # snapshot đầu tiên của mạng ⇒ không sinh "created" cho mọi thứ
                out.append(ChangeEvent(net, ext, when, "created", level=level, source="diff"))
            continue
        for f in DIFF_FIELDS:
            a, b = _norm(f, before.get(f)), _norm(f, now.get(f))
            if not _same(a, b):
                if f == "schedule":
                    a, b = before.get(f), now.get(f)
                    a = json.loads(a) if isinstance(a, str) else a
                    b = json.loads(b) if isinstance(b, str) else b
                out.append(
                    ChangeEvent(
                        net, ext, when, "update", level=level, field=f, old=fmt(a), new=fmt(b), source="diff"
                    )
                )
    for key in p.keys() - c.keys():
        net, level, ext = key
        out.append(ChangeEvent(net, ext, when, "missing", level=level, source="diff"))
    return out


def event_key(e: ChangeEvent) -> str:
    parts = [
        e.network,
        e.ext_id,
        e.event_time.isoformat(),
        e.type,
        e.field or "",
        e.source,
        e.old or "",
        e.new or "",
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def insert_change(con: duckdb.DuckDBPyConnection, e: ChangeEvent) -> bool:
    """Ghi một event; đã có (cùng `event_key`) ⇒ bỏ qua, trả False."""
    k = event_key(e)
    if con.execute("SELECT 1 FROM change_event WHERE event_key=?", [k]).fetchone():
        return False
    con.execute(
        "INSERT INTO change_event VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [k, e.network, e.level, e.ext_id, e.event_time, e.actor, e.type, e.field, e.old, e.new, e.source,
         json.dumps(e.raw, default=str) if e.raw is not None else None],
    )  # fmt: skip
    return True


# ---- ghi kho -----------------------------------------------------------------------------------------


def _fail(con, net: str, acc: str, stream: str, rep_errors: list[str], e: Exception) -> None:
    con.execute("ROLLBACK")
    rep_errors.append(f"{stream} [{acc}]: {type(e).__name__}: {e}")
    _set_state(con, net, acc, stream, None, "error", 0)
    _log_error(con, net, stream, acc, str(e)[:1000])


def _prev_rows(con, net: str, acc: str, day: date) -> list[dict]:
    cur = con.execute(
        "SELECT * FROM config_snapshot WHERE network=? AND account_id IS NOT DISTINCT FROM ? AND date = "
        "(SELECT max(date) FROM config_snapshot "
        "WHERE network=? AND account_id IS NOT DISTINCT FROM ? AND date < ?)",
        [net, acc, net, acc, day],
    )
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]


def _insert_snapshot(con, day: date, r: ConfigRow) -> None:
    vals = []
    for c in SNAP_COLS:
        v = getattr(r, c)
        if c in SET_FIELDS and v is not None:
            v = sorted(v)
        elif c in ("schedule", "raw") and v is not None:
            v = json.dumps(v, default=str)
        vals.append(v)
    cols = ", ".join(SNAP_COLS)
    con.execute(
        f"INSERT INTO config_snapshot (date, {cols}) VALUES (?, {', '.join('?' * len(SNAP_COLS))})",
        [day, *vals],
    )


def write_aliases(con: duckdb.DuckDBPyConnection, source: str, pairs) -> int:
    """(ext_app_id, store app_id) ⇒ `app_alias` (khoá source + ext_app_id; ghi đè). Trả số cặp."""
    n = 0
    for ext, app in pairs:
        if ext and app and str(ext) != str(app):
            con.execute(
                "INSERT INTO app_alias VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET app_id=excluded.app_id",
                [source, str(ext), str(app)],
            )
            n += 1
    return n


def take_snapshot(
    con: duckdb.DuckDBPyConnection, source: ConfigSource, *, day: date, accounts: list[str] | None = None
) -> SnapshotReport:
    net = source.network
    rep = SnapshotReport(net, day)
    rep.accounts = list(accounts) if accounts else list(source.accounts())
    for acc in rep.accounts:
        con.execute("BEGIN")
        try:
            rows = [
                r if r.account_id else dataclasses.replace(r, account_id=acc) for r in source.pull_config(acc)
            ]
            con.execute(
                "DELETE FROM config_snapshot "
                "WHERE date=? AND network=? AND account_id IS NOT DISTINCT FROM ?",
                [day, net, acc],
            )
            seen: set[tuple[str, str]] = set()
            for r in rows:
                if (r.level, r.ext_id) in seen:  # mạng trả trùng (phân trang) ⇒ giữ bản đầu
                    continue
                seen.add((r.level, r.ext_id))
                _insert_snapshot(con, day, r)
            write_aliases(con, net, getattr(source, "app_aliases", list)())
            uniq = {(r.level, r.ext_id): r for r in reversed(rows)}.values()
            prev = _prev_rows(con, net, acc, day)
            # chụp lại cùng ngày ⇒ diff của ngày đó tính lại từ đầu (không giữ cả 50→60 lẫn 50→70)
            exts = sorted({r.ext_id for r in uniq} | {str(p["ext_id"]) for p in prev})
            if exts:
                con.execute(
                    "DELETE FROM change_event WHERE source='diff' AND network=? AND event_time=? "
                    "AND list_contains(?, ext_id)",
                    [net, datetime.combine(day, time()), exts],
                )
            n_ev = sum(insert_change(con, e) for e in diff_snapshots(prev, uniq, day=day))
            _set_state(con, net, acc, "config", day.isoformat(), "ok", len(seen))
            con.execute("COMMIT")
            rep.rows += len(seen)
            rep.events += n_ev
        except Exception as e:
            _fail(con, net, acc, "config", rep.errors, e)
    return rep


def sync_changes(
    con: duckdb.DuckDBPyConnection, source: ChangeLogSource, account: str, since: datetime
) -> int:
    """Kéo log thay đổi của nền tảng; trả số event MỚI. Lỗi ⇒ ném lên (caller ghi lỗi)."""
    net = getattr(source, "network", "?")
    con.execute("BEGIN")
    try:
        n, last = 0, None
        for e in source.pull_changes(account, since):
            n += insert_change(con, e)
            last = max(last, e.event_time) if last else e.event_time
        _set_state(con, net, account, "changes", last.isoformat() if last else None, "ok", n)
        con.execute("COMMIT")
        return n
    except Exception:
        con.execute("ROLLBACK")
        raise


def upsert_geo(con, m: GeoMetricRow) -> None:
    sets = ", ".join(f"{c}=excluded.{c}" for c in GEO_COLS)
    con.execute(
        f"INSERT INTO campaign_geo_daily (date, network, campaign_ext_id, geo, {', '.join(GEO_COLS)}, extra) "
        f"VALUES (?, ?, ?, ?, {', '.join('?' * len(GEO_COLS))}, ?) ON CONFLICT DO UPDATE SET {sets}, "
        "extra=excluded.extra",
        [m.date, m.network, m.campaign_ext_id, m.geo, *[getattr(m, c) for c in GEO_COLS],
         json.dumps(m.extra, default=str) if m.extra else None],
    )  # fmt: skip


def sync_geo_metrics(
    con: duckdb.DuckDBPyConnection, source: ConfigSource, account: str, date_from: date, date_to: date
) -> int:
    net = source.network
    con.execute("BEGIN")
    try:
        n = 0
        for m in source.pull_geo_metrics(account, date_from, date_to):
            upsert_geo(con, m)
            n += 1
        _set_state(con, net, account, "geo_metrics", date_to.isoformat(), "ok", n)
        con.execute("COMMIT")
        return n
    except Exception:
        con.execute("ROLLBACK")
        raise


def run_snapshot(
    con: duckdb.DuckDBPyConnection,
    source: Any,
    *,
    day: date,
    cfg: Ingest,
    accounts: list[str] | None = None,
    metrics: bool = True,
) -> SnapshotReport:
    """Một mạng: cấu hình (+diff) → log thay đổi (nếu mạng có) → số theo geo. Lỗi stream nào ghi stream đó."""
    rep = take_snapshot(con, source, day=day, accounts=accounts)
    net = source.network
    for acc in rep.accounts:
        if isinstance(source, ChangeLogSource):
            cur = _state(con, net, acc, "changes")
            floor = datetime.combine(day - timedelta(days=CHANGES_LOOKBACK_DAYS), time())
            since = max(floor, datetime.fromisoformat(cur) - timedelta(days=1)) if cur else floor
            try:
                rep.api_events += sync_changes(con, source, acc, since)
            except Exception as e:
                _record(con, net, acc, "changes", rep.errors, e)
        if metrics:
            cur = _state(con, net, acc, "geo_metrics")
            date_from = (
                date.fromisoformat(cur) - timedelta(days=cfg.lookback_days)
                if cur
                else day - timedelta(days=cfg.default_since_days)
            )
            try:
                rep.geo_rows += sync_geo_metrics(con, source, acc, min(date_from, day), day)
            except Exception as e:
                _record(con, net, acc, "geo_metrics", rep.errors, e)
    return rep


def _record(con, net, acc, stream, errors, e) -> None:
    errors.append(f"{stream} [{acc}]: {type(e).__name__}: {e}")
    _set_state(con, net, acc, stream, None, "error", 0)
    _log_error(con, net, stream, acc, str(e)[:1000])
