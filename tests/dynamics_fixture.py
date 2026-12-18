"""Dữ liệu cho P6 (động lực học + hệ gen), sinh bằng code (id giả, < 1 s).

- `make_dynamics_store`: 6 cụm × 10 creative, 10 tuần, tín hiệu cài sẵn:
  cụm 2 tỉ trọng spend tăng mạnh, cụm 4 tăng nhẹ, cụm 0 giảm mạnh, cụm 5 giảm nhẹ, cụm 1 và 3 phẳng;
  tâm có trọng số spend của cụm 3 dịch đều sang phải; 3 ad đối thủ mới/tuần vào cụm 2 từ tuần 6;
  tỉ lệ thắng (nhãn) ở cụm 2 tăng dần. Cụm −1 là nhiễu. Kèm creative có đường cong nhàm biết trước
  (không nằm trên bản đồ).
- `make_decay`: chuỗi IPM ngày theo mô hình suy giảm biết trước ⇒ ngày hết hiệu quả tính giải tích.
- `make_genome_store`: hệ số trục thật theo nhánh (`game/puzzle` thích `color`, `game/casual` thích `people`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from predict_fixture import _entity, cid

from morphospace.space.axes import AXES, AXES_VERSION

W0 = date(2026, 9, 7)  # thứ Hai
N_WEEKS = 10
LAST = W0 + timedelta(days=7 * N_WEEKS - 1)  # 2026-11-15 (Chủ nhật)
SPACE_ID = "sp-dyn-1"
APPS = {"com.syn.match": "game/puzzle/match3", "com.syn.block": "game/puzzle/block",
        "com.syn.idle": "game/casual/idle"}  # fmt: skip
CENTERS = {0: (0, 0), 1: (20, 0), 2: (0, 20), 3: (20, 20), 4: (40, 0), 5: (40, 20)}
PER_CLUSTER = 10
CPM = 8.0
RATIO = 0.5
POINT_SQL = (
    "INSERT INTO space_point (space_id, creative_id, x, y, cluster, is_fit) VALUES (?, ?, ?, ?, ?, true)"
)


def share(k: int, w: int) -> float:
    """Tỉ trọng spend cài sẵn của cụm k ở tuần w (tổng = 1 mọi tuần)."""
    return {0: 0.30 - 0.03 * w, 1: 0.15, 2: 0.05 + 0.03 * w, 3: 0.15, 4: 0.08 + 0.012 * w,
            5: 0.27 - 0.012 * w}[k]  # fmt: skip


# ---- đường cong nhàm -------------------------------------------------------------------------------


def curve(kind: str, t, a: float, c: float, b: float = 0.0, lam: float = 1.0, k: float = 1.0):
    t = np.asarray(t, dtype=float)
    if kind == "exp":
        return a * np.exp(-b * t) + c
    if kind == "weibull":
        return a * np.exp(-((t / lam) ** k)) + c
    return np.full_like(t, a + c)


def true_end(kind: str, a: float, c: float, ratio: float = RATIO, b: float = 0.0, lam: float = 1.0,
             k: float = 1.0) -> float | None:  # fmt: skip
    """t mà a·g(t) + c = ratio·(a + c); g = e^(−bt) hoặc e^(−(t/λ)^k)."""
    q = (ratio * (a + c) - c) / a
    if kind == "flat" or q <= 0:
        return None
    x = math.log(1 / q)
    return x / b if kind == "exp" else lam * x ** (1 / k)


def make_decay(kind: str, *, a: float = 10.0, c: float = 1.0, b: float = 0.05, lam: float = 30.0,
               k: float = 2.0, days: int = 40, noise: float = 0.05, imps_day: int = 2000,
               seed: int = 0) -> pd.DataFrame:  # fmt: skip
    """Chuỗi ngày (t, impressions, installs, ipm) — IPM = đường cong × (1 + nhiễu)."""
    rng = np.random.default_rng(seed)
    t = np.arange(days, dtype=float)
    ipm = curve(kind, t, a, c, b=b, lam=lam, k=k) * (1 + rng.normal(0, noise, days))
    ipm = np.maximum(ipm, 0.0)
    imps = np.full(days, imps_day, dtype=np.int64)
    return pd.DataFrame({"t": t, "impressions": imps, "installs": ipm * imps / 1000, "ipm": ipm})


# (tên, kiểu, tham số, tuổi tại LAST)
FATIGUE_SPECS: list[tuple[str, str, dict, int]] = [
    ("fa", "exp", {"b": 0.03}, 35),  # hết ~ngày 26.6 ⇒ hồi cứu: hết 6 ngày sau mốc cắt; hiện tại: đã hết
    ("fb", "exp", {"b": 0.02}, 45),  # hết ~40 ⇒ hồi cứu: hết 9 ngày sau mốc cắt
    ("fc", "exp", {"b": 0.015}, 50),  # hết ~53 ⇒ hiện tại: còn ~3 ngày ⇒ sắp nhàm
    ("fd", "exp", {"b": 0.025}, 30),  # hết ~32 ⇒ hiện tại: còn ~2 ngày ⇒ sắp nhàm
    ("fe", "exp", {"b": 0.01}, 40),  # hết ~80 ⇒ còn xa
    ("ff", "flat", {}, 40),  # không suy giảm
    ("fw", "weibull", {"lam": 30.0, "k": 2.0}, 33),  # hết ~26.8 ⇒ hồi cứu: hết ~8 ngày sau mốc cắt
    ("fg", "exp", {"b": 0.04}, 28),  # hết ~20 ⇒ hồi cứu: hết ~6 ngày sau mốc cắt
]


@dataclass
class DynFixture:
    space_id: str = SPACE_ID
    clusters: dict[int, list[str]] = field(default_factory=dict)
    noise: list[str] = field(default_factory=list)
    competitor: list[str] = field(default_factory=list)
    weeks: list[date] = field(default_factory=list)
    last: date = LAST
    fatigue: dict[str, str] = field(default_factory=dict)  # tên → creative_id
    fatigue_end: dict[str, date | None] = field(default_factory=dict)  # tên → ngày hết thật
    app: dict[str, str] = field(default_factory=dict)


def _apps(con) -> None:
    for a, g in APPS.items():
        con.execute(
            "INSERT INTO app (id, name, genre_path) VALUES (?, ?, ?) ON CONFLICT DO NOTHING", [a, a, g]
        )
        _entity(con, "meta", "campaign", f"camp-{a}", None, a, "APP_INSTALLS")
        _entity(con, "meta", "adgroup", f"as-{a}", f"camp-{a}", a)


def _insert_metrics(con, rows: list[tuple]) -> None:
    cols = [
        "date",
        "network",
        "ad_ext_id",
        "creative_id",
        "geo",
        "spend",
        "impressions",
        "clicks",
        "installs",
    ]
    df = pd.DataFrame(rows, columns=cols)
    con.register("_dyn_rows", df)
    con.execute(f"INSERT INTO metric_daily ({', '.join(cols)}) SELECT * FROM _dyn_rows")
    con.unregister("_dyn_rows")


def _space(con, n_fit: int) -> None:
    con.execute(
        "INSERT INTO space_model (id, method, embed_space, segment, embed_model, embed_model_version, "
        "axes_version, n_fit, is_current) "
        "VALUES (?, 'pca', 'semantic', 'full', 'fake', 'fake-1', ?, ?, true)",
        [SPACE_ID, AXES_VERSION, n_fit],
    )


def _creative(con, c: str, source: str = "own") -> None:
    con.execute(
        "INSERT INTO creative (id, kind, source) VALUES (?, 'image', ?) ON CONFLICT DO NOTHING", [c, source]
    )


def make_dynamics_store(con, *, seed: int = 7, with_fatigue: bool = True) -> DynFixture:
    rng = np.random.default_rng(seed)
    fx = DynFixture(weeks=[W0 + timedelta(weeks=w) for w in range(N_WEEKS)])
    _apps(con)
    apps = list(APPS)
    points: list[tuple] = []
    xs: dict[str, float] = {}
    for k, (cx, cy) in CENTERS.items():
        fx.clusters[k] = []
        for i in range(PER_CLUSTER):
            c = cid(f"dyn-{k}-{i}")
            if k == 3:  # dải ngang ⇒ dời trọng số spend thì tâm dịch
                x, y = 14 + 12 * i / (PER_CLUSTER - 1), cy + rng.normal(0, 0.3)
            else:
                x, y = cx + rng.normal(0, 1), cy + rng.normal(0, 1)
            fx.clusters[k].append(c)
            fx.app[c] = apps[(k * PER_CLUSTER + i) % len(apps)]
            xs[c] = x
            points.append((SPACE_ID, c, float(x), float(y), k))
    for i in range(4):
        c = cid(f"dyn-noise-{i}")
        fx.noise.append(c)
        fx.app[c] = apps[0]
        points.append((SPACE_ID, c, 60.0 + i, 60.0, -1))
    for w in range(6, N_WEEKS):
        for j in range(3):
            c = cid(f"dyn-comp-{w}-{j}")
            fx.competitor.append(c)
            points.append((SPACE_ID, c, float(rng.normal(0, 1)), float(20 + rng.normal(0, 1)), 2))
    for c in [*fx.competitor]:
        _creative(con, c, "competitor")
    for c in [c for cs in fx.clusters.values() for c in cs] + fx.noise:
        _creative(con, c)
        _entity(con, "meta", "ad", f"ad-{c[:12]}", f"as-{fx.app[c]}", None)
    _space(con, len(points))
    con.executemany(
        "INSERT INTO space_point (space_id, creative_id, x, y, cluster, is_fit) VALUES (?, ?, ?, ?, ?, true)",
        points,
    )

    rows: list[tuple] = []
    labels: list[tuple] = []
    for w, wk in enumerate(fx.weeks):
        for k, cs in fx.clusters.items():
            total = 1000.0 * share(k, w) * math.exp(rng.normal(0, 0.05))
            if k == 3:
                mu = 15 + 1.2 * w
                wts = np.array([math.exp(-((xs[c] - mu) ** 2) / 8) for c in cs]) + 1e-3
            else:
                wts = np.exp(rng.normal(0, 0.1, len(cs)))
            wts = wts / wts.sum()
            p_win = min(0.9, 0.1 + 0.08 * w) if k == 2 else 0.2
            for c, wt in zip(cs, wts, strict=True):
                for d in range(7):
                    spend = total * wt / 7
                    imps = int(spend / CPM * 1000)
                    rows.append((wk + timedelta(days=d), "meta", f"ad-{c[:12]}", c, "US", spend, imps,
                                 int(imps * 0.01), imps * 5.0 / 1000))  # fmt: skip
                app = fx.app[c]
                rp, win = float(rng.uniform()), bool(rng.uniform() < p_win)
                labels.append((c, f"meta|as-{app}|{wk}", "ipm", rp, win, "v1", app, "meta", f"as-{app}", wk))
        for c in fx.noise:
            for d in range(7):
                rows.append((wk + timedelta(days=d), "meta", f"ad-{c[:12]}", c, "US", 2.0, 250, 2, 1.25))
    for w in range(6, N_WEEKS):
        for j in range(3):
            c = cid(f"dyn-comp-{w}-{j}")
            con.execute(
                "INSERT INTO competitor_ad (source, ext_id, advertiser, creative_id, first_seen, last_seen) "
                "VALUES ('meta_library', ?, 'Rival', ?, ?, ?)",
                [f"rv-{w}-{j}", c, fx.weeks[w] + timedelta(days=1), LAST],
            )
    con.executemany(
        "INSERT INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, app_id, network, "
        "adset_ext_id, week) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        labels,
    )
    if with_fatigue:
        add_fatigue_creatives(con, fx, rows)
    _insert_metrics(con, rows)
    return fx


def add_fatigue_creatives(con, fx: DynFixture, rows: list[tuple], seed: int = 11) -> None:
    for n, (name, kind, params, age) in enumerate(FATIGUE_SPECS):
        c = cid(f"dyn-fat-{name}")
        _creative(con, c)
        _entity(con, "meta", "ad", f"ad-{c[:12]}", "as-com.syn.match", None)
        fx.fatigue[name] = c
        fx.app[c] = "com.syn.match"
        start = fx.last - timedelta(days=age - 1)
        df = make_decay(kind, days=age, seed=seed + n, **params)
        for t, imps, inst in zip(df["t"], df["impressions"], df["installs"], strict=True):
            rows.append((start + timedelta(days=int(t)), "meta", f"ad-{c[:12]}", c, "US",
                         imps * CPM / 1000, int(imps), int(imps * 0.01), float(inst)))  # fmt: skip
        te = true_end(kind, 10.0, 1.0, **params)
        fx.fatigue_end[name] = None if te is None else start + timedelta(days=math.ceil(te))


# ---- hệ gen ---------------------------------------------------------------------------------------

GENOME_APPS = {
    "com.gen.match": "game/puzzle/match3",
    "com.gen.block": "game/puzzle/block",
    "com.gen.idle": "game/casual/idle",
    "com.gen.merge": "game/casual/merge",
}
AXIS_NAMES = [a.name for a in AXES]


def branch_beta(genre: str) -> dict[str, float]:
    """Hệ số trục thật theo nhánh (phần còn lại 0)."""
    if genre.startswith("game/puzzle"):
        return {"color": 2.0, "people": -0.5}
    return {"people": 2.0, "color": -0.5}


@dataclass
class GenomeFixture:
    ids: dict[str, list[str]] = field(default_factory=dict)  # app → creative
    axes: dict[str, np.ndarray] = field(default_factory=dict)
    held_out: list[str] = field(default_factory=list)  # creative chưa có nhãn của app mới (game/puzzle/new)


def make_genome_store(con, *, seed: int = 3, per_app: int = 60, weeks: int = 6, group: int = 6,
                      noise: float = 0.3, with_space: bool = True) -> GenomeFixture:  # fmt: skip
    rng = np.random.default_rng(seed)
    gx = GenomeFixture()
    apps = {**GENOME_APPS, "com.gen.new": "game/puzzle/new"}
    for a, g in apps.items():
        con.execute(
            "INSERT INTO app (id, name, genre_path) VALUES (?, ?, ?) ON CONFLICT DO NOTHING", [a, a, g]
        )
    axis_rows, labels, points = [], [], []
    start = date(2026, 9, 7)
    for a, g in apps.items():
        gx.ids[a] = []
        beta = branch_beta(g)
        for i in range(per_app if a != "com.gen.new" else 40):
            c = cid(f"gen-{a}-{i}")
            v = rng.uniform(0, 1, len(AXIS_NAMES))
            gx.ids[a].append(c)
            gx.axes[c] = v
            _creative(con, c)
            axis_rows.extend((c, n, float(x), AXES_VERSION) for n, x in zip(AXIS_NAMES, v, strict=True))
            # cụm theo trục color (puzzle thắng ở cụm 1 = color cao)
            col = float(v[AXIS_NAMES.index("color")])
            points.append((SPACE_ID, c, col * 10, float(i % 7), int(col > 0.5)))
        if a == "com.gen.new":
            gx.held_out = list(gx.ids[a])
            continue
        for w in range(weeks):
            chosen = rng.choice(len(gx.ids[a]), size=(per_app // group, group), replace=False)
            for gi, idx in enumerate(chosen):
                cs = [gx.ids[a][j] for j in idx]
                q = np.array(
                    [sum(beta.get(n, 0.0) * gx.axes[c][AXIS_NAMES.index(n)] for n in beta) for c in cs]
                )
                q = q + rng.normal(0, noise, len(cs))
                order = np.argsort(np.argsort(q))
                for c, r in zip(cs, order, strict=True):
                    rp = float((r + 1) / len(cs))
                    labels.append((c, f"meta|as-{a}-{gi}|w{w}", "ipm", rp, rp > 0.8, "v1", a, "meta",
                                   f"as-{a}-{gi}", start + timedelta(weeks=w)))  # fmt: skip
    con.executemany(
        "INSERT INTO axis_value (creative_id, axis, value, formula_version) VALUES (?, ?, ?, ?)", axis_rows
    )
    con.executemany(
        "INSERT INTO label (creative_id, context, metric, rank_pct, is_win, rule_version, app_id, network, "
        "adset_ext_id, week) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        labels,
    )
    if with_space:
        _space(con, len(points))
        con.executemany(
            POINT_SQL,
            points,
        )
    return gx
