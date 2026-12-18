"""Dữ liệu cho P4 (nhãn + dự báo), sinh bằng code (không tệp nhị phân, id giả).

- `make_label_table`: bảng tay nhỏ, biết trước rank / ai qua ngưỡng / ai thắng.
- `make_synthetic_store`: 120 creative, 8 tuần, tín hiệu cài sẵn (IPM thật = f(trục `color`, chiều
  0 của vector) + nhiễu
  log-normal) ⇒ mô hình học được, thứ tự ngẫu nhiên thì không.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from morphospace.space.axes import AXES, AXES_VERSION
from morphospace.store import vectors

W1 = date(2026, 11, 30)  # thứ Hai
W2 = date(2026, 12, 7)
DIM = 32
EMBED_MODEL = "fake-siglip2"
EMBED_VERSION = "fake-1"
GENRES = {"com.syn.match": "game/puzzle/match3", "com.syn.idle": "game/casual/idle"}
NETWORKS = ("meta", "tiktok")
GEOS = ("US", "VN", "BR")


def cid(name: str) -> str:
    return hashlib.sha256(f"syn-{name}".encode()).hexdigest()


def _entity(con, network, kind, ext_id, parent, app_id, objective=None):
    con.execute(
        "INSERT INTO ad_entity (network, kind, ext_id, parent_ext_id, app_id, objective) VALUES (?, "
        "?, ?, ?, ?, ?) "
        "ON CONFLICT DO NOTHING",
        [network, kind, ext_id, parent, app_id, objective],
    )


def add_group(con, network, adset, app_id, objective, *, campaign=None):
    camp = campaign or f"camp-{adset}"
    _entity(con, network, "campaign", camp, None, app_id, objective)
    _entity(con, network, "adgroup", adset, camp, app_id)


def add_unit(con, network, adset, creative, start: date, days, *, geo="US", extra=None):
    """`days`: danh sách (spend, impressions, installs, revenue_d7) cho các ngày liên tiếp từ `start`."""
    ad = f"ad-{adset}-{creative[:8]}"
    _entity(con, network, "ad", ad, adset, None)
    for i, (spend, imps, inst, rev) in enumerate(days):
        con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, "
            "impressions, installs, "
            "revenue_d7, extra) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [start + timedelta(days=i), network, ad, creative, geo, spend, imps, inst, rev,
             json.dumps(extra) if extra else None],
        )  # fmt: skip


def steady(ipm: float, spend_day: float = 5.0, imps_day: int = 1000, n: int = 7, rev=None):
    return [(spend_day, imps_day, ipm * imps_day / 1000, rev) for _ in range(n)]


@dataclass
class LabelTable:
    ids: dict[str, str] = field(default_factory=dict)  # tên ngắn → creative_id


def make_label_table(con) -> LabelTable:
    t = LabelTable()
    for n in "ABCDE FGHIJK VWXYZ PQRST MNO".replace(" ", ""):
        t.ids[n] = cid(n)
    # as1 (meta, W1): A 20, B 10, C 10 (hoà), D 5, E 2 ⇒ A thắng (đều, vượt rõ)
    add_group(con, "meta", "as1", "com.app.a", "APP_INSTALLS")
    for n, ipm in zip("ABCDE", (20, 10, 10, 5, 2), strict=True):
        add_unit(con, "meta", "as1", t.ids[n], W1, steady(ipm), extra={"team_rank": "ABCDE".index(n) + 1})
    # as1 tuần 2: chỉ 2 creative ⇒ nhóm nhỏ, bị bỏ
    for n, ipm in zip("AB", (9, 8), strict=True):
        add_unit(con, "meta", "as1", t.ids[n], W2, steady(ipm))
    # as2 (tiktok, W1): F..I tiêu 70/tuần, J K tiêu 35/tuần
    add_group(con, "tiktok", "as2", "com.app.a", "APP_INSTALLS")
    for n, ipm in zip("FGHIJK", (12, 9, 7, 5, 30, 1), strict=True):
        add_unit(con, "tiktok", "as2", t.ids[n], W1, steady(ipm, spend_day=10.0 if n in "FGHI" else 5.0))
    # as3 (meta, W1): V cao nhất tổng nhưng dồn hết vào một ngày ⇒ không có ý nghĩa
    add_group(con, "meta", "as3", "com.app.a", "APP_INSTALLS")
    add_unit(con, "meta", "as3", t.ids["V"], W1, [(5.0, 1000, 140.0, None)] + [(5.0, 1000, 0.0, None)] * 6)
    for n, ipm in zip("WXYZ", (8, 7, 6, 5), strict=True):
        add_unit(con, "meta", "as3", t.ids[n], W1, steady(ipm))
    # as4 (meta, W1): objective CPI. P rẻ nhất (spend 5/ngày, 50 install/ngày ⇒ CPI 0.1)
    add_group(con, "meta", "as4", "com.app.a", "CHEAP_INSTALLS")
    for n, inst in zip("PQRST", (50, 20, 10, 10, 5), strict=True):
        add_unit(con, "meta", "as4", t.ids[n], W1, [(5.0, 1000, float(inst), None)] * 7)
    # as5 (meta, W1): objective ROAS nhưng không có revenue ⇒ rơi về IPM
    add_group(con, "meta", "as5", "com.app.a", "VALUE")
    for n, ipm in zip("MNO", (3, 6, 9), strict=True):
        add_unit(con, "meta", "as5", t.ids[n], W1, steady(ipm))
    # số liệu cấp creative set (AppLovin): không có creative_id ⇒ bị bỏ và được đếm
    for i in range(3):
        con.execute(
            "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, "
            "impressions, installs) "
            "VALUES (?, 'applovin', 'set-1', NULL, 'US', 50, 5000, 20)",
            [W1 + timedelta(days=i)],
        )
    return t


# ---- kho tổng hợp có tín hiệu ----------------------------------------------------------------------


@dataclass
class Synthetic:
    ids: list[str] = field(default_factory=list)
    app: dict[str, str] = field(default_factory=dict)
    quality: dict[str, float] = field(default_factory=dict)  # log-IPM thật (không nhiễu)
    color: dict[str, float] = field(default_factory=dict)
    vec: dict[str, np.ndarray] = field(default_factory=dict)
    weeks: list[date] = field(default_factory=list)


def make_synthetic_store(con, vdb, *, n_creatives: int = 120, weeks: int = 8, seed: int = 7,
                         adsets_per_app_net: int = 3, per_group: int = 6) -> Synthetic:  # fmt: skip
    rng = np.random.default_rng(seed)
    fx = Synthetic()
    apps = list(GENRES)
    for a in apps:
        con.execute("INSERT INTO app (id, name, genre_path) VALUES (?, ?, ?)", [a, a, GENRES[a]])
    vec_rows = []
    axis_rows = []
    for i in range(n_creatives):
        c = cid(f"p{i}")
        app = apps[i % 2]
        v = rng.standard_normal(DIM)
        v /= np.linalg.norm(v)
        axes = rng.uniform(0, 1, len(AXES))
        color = float(axes[[a.name for a in AXES].index("color")])
        fx.ids.append(c)
        fx.app[c] = app
        fx.vec[c] = v
        fx.color[c] = color
        fx.quality[c] = 2.0 + 1.6 * (color - 0.5) + 6.0 * float(v[0]) + (0.3 if app == apps[0] else 0.0)
        con.execute("INSERT INTO creative (id, kind, source) VALUES (?, 'image', 'own')", [c])
        vec_rows.append({"creative_id": c, "model": EMBED_MODEL, "model_version": EMBED_VERSION,
                         "segment": "full", "vector": v.astype(np.float32).tolist()})  # fmt: skip
        for a, val in zip(AXES, axes, strict=True):
            axis_rows.append((c, a.name, float(val), AXES_VERSION))
    vectors.upsert(vdb, "semantic", vec_rows, DIM)
    con.executemany(
        "INSERT INTO axis_value (creative_id, axis, value, formula_version) VALUES (?, ?, ?, ?)", axis_rows
    )

    pool = {a: [c for c in fx.ids if fx.app[c] == a] for a in apps}
    rows = []
    start = date(2026, 9, 7)  # thứ Hai
    fx.weeks = [start + timedelta(weeks=w) for w in range(weeks)]
    for net in NETWORKS:
        for app in apps:
            add_group(con, net, f"camp-{net}-{app}", app, "APP_INSTALLS", campaign=f"camp-{net}-{app}")
            for s in range(adsets_per_app_net):
                adset = f"as-{net}-{app}-{s}"
                _entity(con, net, "adgroup", adset, f"camp-{net}-{app}", app)
                geo = GEOS[s % len(GEOS)]
                for wk in fx.weeks:
                    chosen = rng.choice(len(pool[app]), per_group, replace=False)
                    for j in chosen:
                        c = pool[app][j]
                        ad = f"ad-{adset}-{c[:8]}"
                        _entity(con, net, "ad", ad, adset, None)
                        ipm_true = np.exp(fx.quality[c] + rng.normal(0, 0.3))
                        for d in range(7):
                            imps = int(rng.integers(2000, 5000))
                            inst = float(rng.poisson(ipm_true * imps / 1000))
                            rows.append(
                                (wk + timedelta(days=d), net, ad, c, geo, imps * 8.0 / 1000, imps, inst)
                            )
    import pandas as pd

    cols = ["date", "network", "ad_ext_id", "creative_id", "geo", "spend", "impressions"]
    df = pd.DataFrame(rows, columns=[*cols, "installs"])
    con.register("_syn_rows", df)
    con.execute(
        "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, installs) "
        "SELECT date, network, ad_ext_id, creative_id, geo, spend, impressions, installs FROM _syn_rows "
        "ON CONFLICT DO NOTHING"
    )
    con.unregister("_syn_rows")
    return fx


def add_fake_space(con, fx: Synthetic, space_id: str = "sp-test-1") -> str:
    """Không gian hiện hành giả: x ≈ trục color, y ≈ chiều 0 của vector (để địa hình có hướng rõ)."""
    con.execute(
        "INSERT INTO space_model (id, method, embed_space, segment, embed_model, "
        "embed_model_version, axes_version, "
        "n_fit, is_current) VALUES (?, 'pca', 'semantic', 'full', ?, ?, ?, ?, true)",
        [space_id, EMBED_MODEL, EMBED_VERSION, AXES_VERSION, len(fx.ids)],
    )
    con.executemany(
        "INSERT INTO space_point (space_id, creative_id, x, y, cluster, is_fit) VALUES (?, ?, ?, ?, 0, true)",
        [(space_id, c, fx.color[c] * 10, float(fx.vec[c][0]) * 30) for c in fx.ids],
    )
    return space_id
