"""Thị trường creative tổng hợp CÓ ĐÁP ÁN — để kiểm phương pháp P13 trước khi có dữ liệu thật.

Mô hình sinh (cùng dạng với `model.py`, tham số biết trước):

    y_igt = r0 + r_pos(x_i) + order_i + e_i + u_g − a_own·Σ_j K_σ(d_ij)·ñ_own(j,g,t)
            − a_comp·Σ_k K_σ(d_ik)·ñ_comp(k,g,t) − w_freq·log(1 + F_igt/10 000) − w_age·age_it

installs ~ Poisson(impressions · e^y / 1000). Vị trí x chuẩn hoá (trung vị khoảng cách cặp = 1) nên σ là trên
cùng thang với ước lượng. r_pos = nghiêng tuyến tính + vài "đồi" giữa các motif; kịch bản `branching` đặt một
motif rất đông trên đỉnh đồi rộng (điểm phân nhánh: gradient 0, cạnh tranh hẹp hơn đồi).

Đối thủ: ad nền quanh các motif + "bản nhái" (3 ad sát vị trí một creative của mình, chạy ở đúng geo của nó
từ giữa đời) ⇒ nguyên nhân chết thật: `imitated`; creative tiêu nhiều mà không ai nhái ⇒ `wearout`.
Chuỗi cảnh: 3–5 loại cảnh khác nhau; hiệu ứng thứ tự = điểm chuyển cảnh (ma trận B) + cảnh mở đầu.
Lượt hiển thị là ngoại sinh (không phụ thuộc hiệu quả) — đơn giản hơn nền tảng thật (D-5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from morphospace.ecology import density as dens
from morphospace.ecology.diagnose import decompose
from morphospace.ecology.kernel import GaussianKernel
from morphospace.ecology.model import FREQ_UNIT
from morphospace.ecology.space import median_pairwise, sqdist

W0 = date(2026, 6, 1)  # thứ Hai
GEOS = ("DE", "FR", "IT", "ES", "NL", "PL")
N_SCENES = 8
SCENE_DUR = (0.8, 0.8, 2.0, 2.0, 2.0, 4.0, 4.0, 0.8)
SCENE_TEXT = frozenset({1, 3, 6})
SCENE_SPEECH = frozenset({0, 3, 4, 7})
EMBED_MODEL = ("sim-embed", "1")
SHOT_MODEL = ("sim", "1")
SIM_NETWORK = "sim"
SIM_APP = "com.sim.app"
SPREAD = 0.5  # độ toả của creative quanh tâm motif (thang thô, tâm ~ N(0, 1))


class SimRefused(RuntimeError):
    """Kho đã có creative thật (không phải mô phỏng): không ghi đè/trộn."""


@dataclass(frozen=True)
class Scenario:
    name: str = "base"
    n_creatives: int = 120
    n_geos: int = 4
    n_weeks: int = 12
    dim: int = 6
    n_motifs: int = 5
    alpha_amp: float = 0.6  # a_own
    sigma: float = 0.35  # độ rộng nhân cạnh tranh (thang chuẩn hoá)
    comp_amp: float = 0.4  # a_comp
    w_freq: float = 0.25
    w_age: float = 0.03
    order_effect: float = 0.5
    competitor_rate: float = 3  # ad đối thủ nền mới mỗi tuần
    branching: bool = False
    imitation_share: float = 0.3
    solo_share: float = 0.15  # creative ở rìa motif, tiêu nhiều ⇒ chết vì chạy lâu
    seed: int = 0
    sigma_axes: float | None = None  # ARD thật: σ riêng cho `axes_dims` chiều cuối
    axes_dims: int = 2
    noise_sd: float = 0.2  # ε_igt: nhiễu log-hiệu quả ngoài mô hình (ngoài nhiễu Poisson của installs)
    shock_sd: float = 0.1  # cú sốc chung creative × tuần (mọi geo)
    noise_seed: int | None = None  # hạt riêng cho nhiễu kết quả (ε + Poisson); None ⇒ theo `seed`


SCENARIOS: dict[str, Scenario] = {
    "base": Scenario(),
    "no_order": Scenario(name="no_order", order_effect=0.0),
    "no_competition": Scenario(name="no_competition", alpha_amp=0.0, comp_amp=0.0, imitation_share=0.0),
    "branching": Scenario(name="branching", branching=True, order_effect=0.0),
}


def scenario(name: str, **kw) -> Scenario:
    if name not in SCENARIOS:
        raise ValueError(f"kịch bản lạ: {name} (có: {', '.join(SCENARIOS)})")
    return replace(SCENARIOS[name], **kw)


@dataclass
class SimMarket:
    scenario: Scenario
    units: pd.DataFrame  # creative_id, geo, week, impressions, installs, clicks, + thành phần thật
    competitor: pd.DataFrame  # ext_id, creative_id, first_seen, last_seen, regions, est_reach, imitates
    ids_own: list[str]
    ids_comp: list[str]
    X: np.ndarray  # [own + comp, dim] chuẩn hoá
    motif: np.ndarray  # motif của từng dòng X
    centers: np.ndarray  # tâm motif (chuẩn hoá)
    seqs: dict[str, list[int]]  # creative → loại cảnh theo thứ tự
    scene_centers: np.ndarray  # [N_SCENES, dim + 1]
    weeks: list[date]
    geos: list[str]
    truth: dict
    bumps: list[tuple[np.ndarray, float, float]] = field(default_factory=list)
    tilt: float = 0.0
    own_density: pd.DataFrame | None = None
    comp_density: pd.DataFrame | None = None

    @property
    def ids(self) -> list[str]:
        return self.ids_own + self.ids_comp

    def position(self, cid: str) -> np.ndarray:
        return self.X[self.ids.index(cid)]

    def true_r(self, Xq: np.ndarray) -> np.ndarray:
        """Phần vị trí của sức sống nội tại r(x) (không gồm thứ tự cảnh / nhiễu creative)."""
        return self.truth["r0"] + r_pos(np.atleast_2d(Xq), self.tilt, self.bumps)

    def true_crowding(self, Xq: np.ndarray, geo: str, week: date) -> tuple[np.ndarray, np.ndarray]:
        Xq = np.atleast_2d(Xq)
        sig, n_emb = _sigma(self.scenario)
        res = []
        for df, ids in ((self.own_density, self.ids_own), (self.comp_density, self.ids_comp)):
            sub = df[(df["geo"] == geo) & (df["week"] == week)]
            n = np.zeros(len(ids))
            pos = {c: i for i, c in enumerate(ids)}
            for c, v in zip(sub["creative_id"], sub["n_norm"], strict=True):
                n[pos[c]] += v
            Xs = self.X[: len(self.ids_own)] if ids is self.ids_own else self.X[len(self.ids_own) :]
            res.append(dens.smooth(Xq, Xs, n, sig, n_emb=n_emb) if len(Xs) else np.zeros(len(Xq)))
        return res[0], res[1]

    def true_growth(self, Xq: np.ndarray, geo: str, week: date) -> np.ndarray:
        """Độ thích nghi xâm nhập THẬT của creative mới (F = 0, tuổi 0) tại x, geo, tuần."""
        sc = self.scenario
        c_own, c_comp = self.true_crowding(Xq, geo, week)
        u = self.truth["geo_fe"][geo]
        return self.true_r(Xq) + u - sc.alpha_amp * c_own - sc.comp_amp * c_comp


def _sigma(sc: Scenario):
    if sc.sigma_axes is None:
        return sc.sigma, None
    return (sc.sigma, sc.sigma_axes), sc.dim - sc.axes_dims


def r_pos(X: np.ndarray, tilt: float, bumps) -> np.ndarray:
    out = tilt * X[:, 0]
    for c, a, w in bumps:
        out = out + a * np.exp(-((X - c) ** 2).sum(1) / (2 * w * w))
    return out


def _grad_r(x: np.ndarray, tilt: float, bumps) -> np.ndarray:
    g = np.zeros_like(x)
    g[0] = tilt
    for c, a, w in bumps:
        g = g + a * np.exp(-((x - c) ** 2).sum() / (2 * w * w)) * (c - x) / (w * w)
    return g


def _cid(sc: Scenario, kind: str, i: int) -> str:
    return hashlib.sha256(f"sim|{sc.name}|{sc.seed}|{kind}|{i}".encode()).hexdigest()


def _order_tables(rng) -> tuple[np.ndarray, np.ndarray]:
    start = np.zeros(N_SCENES)
    perm = rng.permutation(N_SCENES)
    start[perm[:2]] = 1.0
    start[perm[2:4]] = -1.0
    B = np.zeros((N_SCENES, N_SCENES))
    pairs = [(a, b) for a in range(N_SCENES) for b in range(N_SCENES) if a != b]
    pick = rng.choice(len(pairs), 10, replace=False)
    for n, p in enumerate(pick):
        B[pairs[p]] = 1.0 if n < 5 else -1.0
    return start, B


def order_score(seq: list[int], start: np.ndarray, B: np.ndarray) -> float:
    return float(start[seq[0]] + sum(B[a, b] for a, b in zip(seq, seq[1:], strict=False)))


def simulate(sc: Scenario) -> SimMarket:
    rng = np.random.default_rng(sc.seed)
    W, G = sc.n_weeks, min(sc.n_geos, len(GEOS))
    weeks = [W0 + timedelta(weeks=k) for k in range(W)]
    geos = list(GEOS[:G])
    end_day = weeks[-1] + timedelta(days=6)

    # ---- vị trí ----
    centers = rng.normal(0, 1.0, (sc.n_motifs, sc.dim))
    if sc.branching:  # motif 0 tách xa các motif khác ⇒ cạnh tranh từ motif khác không lệch gradient tại tâm
        centers[0] = centers[0] / np.linalg.norm(centers[0]) * 5.0
    probs = np.full(sc.n_motifs, 1.0 / sc.n_motifs)
    if sc.branching:
        probs = np.full(sc.n_motifs, 0.5 / max(sc.n_motifs - 1, 1))
        probs[0] = 0.5
    m_own = rng.choice(sc.n_motifs, sc.n_creatives, p=probs / probs.sum())
    X_own = centers[m_own] + rng.normal(0, SPREAD, (sc.n_creatives, sc.dim))

    # ---- vòng đời + geo của creative mình ----
    start_w = rng.integers(0, W - 1, sc.n_creatives)
    life = rng.integers(2, W + 1, sc.n_creatives)
    end_w = np.minimum(W - 1, start_w + life - 1)
    geo_sets = []
    for _ in range(sc.n_creatives):
        gs = [g for g in geos if rng.uniform() < 0.75]
        while len(gs) < min(2, G):
            gs = sorted(set(gs) | {geos[int(rng.integers(G))]}, key=geos.index)
        geo_sets.append(gs)

    # ---- đối thủ: nền + bản nhái ----
    comp_rows: list[dict] = []
    X_comp: list[np.ndarray] = []
    m_comp: list[int] = []
    n_bg = int(round(sc.competitor_rate * (W + 6)))
    for _ in range(n_bg):
        m = int(rng.integers(sc.n_motifs)) if not sc.branching else int(rng.choice(sc.n_motifs, p=probs))
        X_comp.append(centers[m] + rng.normal(0, SPREAD, sc.dim))
        m_comp.append(m)
        first = W0 + timedelta(days=int(rng.integers(-42, 7 * W - 3)))  # từ −42 ngày ⇒ mật độ nền ổn định
        last = min(first + timedelta(days=int(rng.integers(7, 43))), end_day)
        regs = [g for g in geos if rng.uniform() < 0.6] or [geos[int(rng.integers(G))]]
        comp_rows.append({"first_seen": first, "last_seen": last, "regions": regs, "imitates": None})
    eligible = [i for i in range(sc.n_creatives) if end_w[i] - start_w[i] + 1 >= 5]
    n_imit = int(round(sc.imitation_share * len(eligible)))
    targets = sorted(rng.choice(eligible, n_imit, replace=False).tolist()) if n_imit else []
    for i in targets:
        span = int(end_w[i] - start_w[i] + 1)
        mw = int(start_w[i] + 2 + rng.integers(0, max(span - 4, 1)))
        for _ in range(3):
            X_comp.append(X_own[i] + rng.normal(0, 0.03, sc.dim))
            m_comp.append(int(m_own[i]))
            first = weeks[mw] + timedelta(days=int(rng.integers(0, 2)))
            comp_rows.append(
                {
                    "first_seen": first,
                    "last_seen": min(first + timedelta(days=int(rng.integers(21, 36))), end_day),
                    "regions": list(geo_sets[i]),
                    "imitates": i,
                }
            )

    # creative "chạy mạnh": ở rìa motif (ít creative giống quanh), lượt hiển thị ×5
    # ⇒ nguyên nhân chết = chạy lâu
    pool = [i for i in range(sc.n_creatives) if i not in set(targets) and end_w[i] - start_w[i] + 1 >= 4]
    far = sorted(pool, key=lambda i: -float(np.linalg.norm(X_own[i] - centers[m_own[i]])))
    solo = sorted(far[: int(round(sc.solo_share * sc.n_creatives))])
    X_all = np.vstack([X_own, np.asarray(X_comp).reshape(-1, sc.dim)])
    scale = median_pairwise(X_all)
    X_all = X_all / scale
    centers = centers / scale
    X_own = X_all[: sc.n_creatives]

    ids_own = [_cid(sc, "own", i) for i in range(sc.n_creatives)]
    ids_comp = [_cid(sc, "comp", k) for k in range(len(comp_rows))]
    imit = [r.pop("imitates") for r in comp_rows]
    comp = pd.DataFrame(comp_rows, columns=["first_seen", "last_seen", "regions"])
    comp.insert(0, "creative_id", ids_comp)
    comp.insert(0, "ext_id", [f"sim-rv-{k}" for k in range(len(comp_rows))])
    comp["est_reach"] = rng.integers(500, 5000, len(comp)).astype(float)
    comp["imitates"] = pd.Series([None if t is None else ids_own[int(t)] for t in imit], dtype=object)

    # ---- r(x): nghiêng + đồi giữa motif; branching: đồi rộng triệt gradient tại motif 0 ----
    # base: nghiêng tuyến tính (chọn lọc có hướng khắp nơi ⇒ motif không phải điểm kỳ
    # dị) + đồi hẹp giữa motif.
    # branching: chỉ một đồi RỘNG đặt đúng tâm motif 0 (∇r = 0, r lõm: hội tụ ổn định)
    # — cạnh tranh hẹp hơn đồi
    # (σ < bề rộng đồi) ⇒ tâm là cực tiểu thích nghi = điểm phân nhánh.
    tilt = 0.0 if sc.branching else 1.2
    bumps: list[tuple[np.ndarray, float, float]] = []
    if sc.branching:
        bumps.append((centers[0].copy(), 1.0, 0.8))
    else:
        pairs = [(a, b) for a in range(sc.n_motifs) for b in range(a + 1, sc.n_motifs)]
        for p in rng.choice(len(pairs), min(3, len(pairs)), replace=False):
            a, b = pairs[p]
            bumps.append(((centers[a] + centers[b]) / 2, 0.5, 0.4))

    # ---- chuỗi cảnh + hiệu ứng thứ tự ----
    scene_centers = rng.normal(0, 1.0, (N_SCENES, sc.dim + 1))
    start_tab, B = _order_tables(rng)
    seqs = {c: rng.choice(N_SCENES, int(rng.integers(3, 6)), replace=False).tolist() for c in ids_own}
    raw_order = np.array([order_score(seqs[c], start_tab, B) for c in ids_own])
    sd = raw_order.std()
    order = sc.order_effect * (raw_order - raw_order.mean()) / sd if sd > 0 else np.zeros(sc.n_creatives)

    r0 = float(np.log(5.0))
    e_i = rng.normal(0, 0.1, sc.n_creatives)
    geo_fe = {g: (0.0 if j == 0 else float(rng.normal(0, 0.2))) for j, g in enumerate(geos)}
    base_imps = np.exp(rng.normal(0.0, 0.5, sc.n_creatives))  # sức chi tương đối
    base_imps[solo] *= 5.0
    geo_mult = {g: float(rng.uniform(0.6, 1.4)) for g in geos}

    # ngân sách tuần mỗi geo cố định, chia cho creative đang chạy theo "sức chi"
    # ⇒ tổng mật độ của mình ổn định
    active_w = {(g, t): 0.0 for g in geos for t in range(W)}
    n_act = {(g, t): 0 for g in geos for t in range(W)}
    for i in range(sc.n_creatives):
        for g in geo_sets[i]:
            for t in range(int(start_w[i]), int(end_w[i]) + 1):
                active_w[(g, t)] += base_imps[i]
                n_act[(g, t)] += 1
    n_mean = float(np.mean([v for v in n_act.values() if v])) if any(n_act.values()) else 1.0
    rows = []
    for i, c in enumerate(ids_own):
        for g in geo_sets[i]:
            cum = 0.0
            for t in range(int(start_w[i]), int(end_w[i]) + 1):
                share = base_imps[i] / active_w[(g, t)] * n_mean
                imps = int(20000 * share * geo_mult[g] * np.exp(rng.normal(0, 0.25))) + 1200
                rows.append((c, g, weeks[t], imps, cum, t - int(start_w[i])))
                cum += imps
    units = pd.DataFrame(rows, columns=["creative_id", "geo", "week", "impressions", "F", "age"])

    # ---- mật độ thật (cùng hàm chuẩn hoá với ước lượng) ----
    own_d = units[["creative_id", "geo", "week"]].copy()
    own_d["n_raw"] = units["impressions"].astype(float)
    own_d["n_norm"] = dens.normalize(own_d["n_raw"])
    comp_d, _ = dens.comp_density(comp, weeks, geos, proxy="days")
    comp_d["n_norm"] = dens.normalize(comp_d["n_raw"]) if not comp_d.empty else []

    sig, n_emb = _sigma(sc)
    kernel = GaussianKernel()
    X_c = X_all[sc.n_creatives :]
    keys = [(g, w) for g in geos for w in weeks]
    kidx = {k: j for j, k in enumerate(keys)}

    def mat(df, ids):
        M = np.zeros((len(ids), len(keys)))
        pos = {c: j for j, c in enumerate(ids)}
        for c, g, w, v in zip(df["creative_id"], df["geo"], df["week"], df["n_norm"], strict=True):
            M[pos[c], kidx[(g, w)]] += v
        return M

    N_own, N_comp = mat(own_d, ids_own), mat(comp_d, ids_comp)

    def kmat(A, Bm):
        if n_emb is None:
            return kernel(sqdist(A, Bm), sig)
        return kernel((sqdist(A[:, :n_emb], Bm[:, :n_emb]), sqdist(A[:, n_emb:], Bm[:, n_emb:])), sig)

    K_own = kmat(X_own, X_own)
    np.fill_diagonal(K_own, 0.0)  # tự cạnh tranh nằm ở tần suất riêng
    M_own = K_own @ N_own
    M_comp = kmat(X_own, X_c) @ N_comp if len(X_c) else np.zeros_like(M_own)
    ci = np.array([ids_own.index(c) for c in units["creative_id"]]) if len(units) else np.array([], int)
    ki = np.array([kidx[(g, w)] for g, w in zip(units["geo"], units["week"], strict=True)])
    units["crowd_own"] = M_own[ci, ki]
    units["crowd_comp"] = M_comp[ci, ki]
    units["L"] = np.log1p(units["F"] / FREQ_UNIT)
    r_i = r0 + r_pos(X_own, tilt, bumps) + order + e_i
    units["r"] = r_i[ci] + np.array([geo_fe[g] for g in units["geo"]])
    units["pen_own"] = sc.alpha_amp * units["crowd_own"]
    units["pen_comp"] = sc.comp_amp * units["crowd_comp"]
    units["pen_wear"] = sc.w_freq * units["L"] + sc.w_age * units["age"]
    pen = units["pen_own"] + units["pen_comp"] + units["pen_wear"]
    shift = float(np.average(pen, weights=units["impressions"])) if len(units) else 0.0
    r0 += shift  # IPM trung bình ≈ 5 dù phạt lớn (chỉ là hằng số, FE hấp thụ)
    units["r"] += shift
    units["y_true"] = units["r"] - pen
    # ε_igt + cú sốc creative × tuần + Poisson: rng RIÊNG ⇒ đổi `noise_seed` giữ nguyên thị trường (vị
    # trí, lịch chạy, đối thủ), chỉ rút lại nhiễu kết quả — để kiểm độ phủ CI có điều kiện trên thị trường
    nrng = np.random.default_rng([sc.seed if sc.noise_seed is None else sc.noise_seed, 13])
    eps = nrng.normal(0.0, sc.noise_sd, len(units)) if sc.noise_sd > 0 else np.zeros(len(units))
    if sc.shock_sd > 0 and len(units):
        cw = units["creative_id"] + "|" + units["week"].astype(str)
        codes, uniq = pd.factorize(cw)
        eps = eps + nrng.normal(0.0, sc.shock_sd, len(uniq))[codes]
    units["eps"] = eps
    lam = units["impressions"].to_numpy() * np.exp(units["y_true"].to_numpy() + eps) / 1000.0
    units["installs"] = nrng.poisson(lam).astype(float)
    units["clicks"] = rng.poisson(units["impressions"].to_numpy() * 0.01)

    # ---- nhãn nguyên nhân chết thật ----
    death = {}
    for c, g in units.groupby("creative_id", sort=False):
        d = decompose(
            g.rename(columns={"y_true": "f", "pen_wear": "wear", "pen_comp": "comp", "pen_own": "own"}),
            min_weeks=3,
            min_decline=0.15,
            share=0.6,
        )
        if d["label"] in ("wearout", "imitated"):
            death[c] = d["label"]

    truth = {
        "scenario": sc.name,
        "seed": sc.seed,
        "a_own": sc.alpha_amp,
        "a_comp": sc.comp_amp,
        "w_freq": sc.w_freq,
        "w_age": sc.w_age,
        "sigma": sc.sigma,
        "order_effect": sc.order_effect,
        "r0": r0,
        "geo_fe": geo_fe,
        "death": death,
        "imitated_targets": [ids_own[i] for i in targets],
        "branching_motif": 0 if sc.branching else None,
        "solo": [ids_own[i] for i in solo],
        "config": asdict(sc),
    }
    if sc.sigma_axes is not None:
        truth["sigma_emb"], truth["sigma_axes"] = sc.sigma, sc.sigma_axes
    return SimMarket(
        sc,
        units,
        comp,
        ids_own,
        ids_comp,
        X_all,
        np.concatenate([m_own, np.asarray(m_comp, dtype=int)]),
        centers,
        seqs,
        scene_centers,
        weeks,
        geos,
        truth,
        bumps,
        tilt,
        own_d,
        comp_d,
    )


# ---- ghi vào kho --------------------------------------------------------------------------------------

SIM_KEY_SQL = "SELECT DISTINCT json_extract_string(lineage, '$.key') FROM creative WHERE lineage IS NOT NULL"


def sim_key(sc: Scenario) -> str:
    return f"{sc.name}-{sc.seed}"


def _clear_sim(con) -> None:
    ids = "SELECT id FROM creative WHERE json_extract_string(lineage, '$.sim') IS NOT NULL"
    for t in ("metric_daily", "shot", "ocr_box", "asr_segment"):
        con.execute(f"DELETE FROM {t} WHERE creative_id IN ({ids})")
    con.execute(f"DELETE FROM space_point WHERE creative_id IN ({ids})")
    con.execute("DELETE FROM space_model WHERE id LIKE 'sp-sim-%'")
    con.execute("DELETE FROM competitor_ad WHERE source = 'sim'")
    con.execute("DELETE FROM ad_entity WHERE network = ?", [SIM_NETWORK])
    con.execute(f"DELETE FROM creative WHERE id IN ({ids})")


def _bulk(con, table: str, cols: list[str], rows: list[tuple]) -> None:
    """INSERT … ON CONFLICT DO NOTHING hàng loạt qua DataFrame (executemany của DuckDB chậm)."""
    if not rows:
        return
    df = pd.DataFrame(rows, columns=cols)
    name = f"_eco_bulk_{table}"
    con.register(name, df)
    con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT * FROM {name} ON CONFLICT DO NOTHING")
    con.unregister(name)


def write_store(cfg, con, vdb, sim: SimMarket) -> dict:
    """Ghi thị trường mô phỏng vào kho (chỉ kho rỗng hoặc kho chỉ có dữ liệu mô phỏng).
    Chạy lại ⇒ không trùng."""
    from morphospace.store import vectors

    sc = sim.scenario
    real = con.execute(
        "SELECT count(*) FROM creative WHERE lineage IS NULL OR json_extract_string(lineage, '$.sim') IS NULL"
    ).fetchone()[0]
    if real:
        raise SimRefused(
            f"Kho đã có {real} creative thật — `ms ecology simulate` chỉ ghi vào kho trống "
            "(dùng MS_DATA_DIR=<thư mục mới>)."
        )
    key = sim_key(sc)
    keys = {r[0] for r in con.execute(SIM_KEY_SQL).fetchall()} - {None}
    if keys and keys != {key}:
        _clear_sim(con)
    lineage = json.dumps({"sim": sc.name, "seed": sc.seed, "key": key})
    con.execute(
        "INSERT INTO app (id, name, genre_path) VALUES (?, 'Sim app', 'game/puzzle/sim') "
        "ON CONFLICT DO NOTHING",
        [SIM_APP],
    )
    ent = [("campaign", "sim-camp", None, SIM_APP), ("adgroup", "sim-adset", "sim-camp", SIM_APP)]
    ent += [("ad", f"sim-ad-{c[:12]}", "sim-adset", None) for c in sim.ids_own]
    _bulk(
        con,
        "ad_entity",
        ["network", "kind", "ext_id", "parent_ext_id", "app_id", "name"],
        [(SIM_NETWORK, k, e, p, a, e) for k, e, p, a in ent],
    )
    _bulk(
        con,
        "creative",
        ["id", "kind", "source", "duration_s", "lineage"],
        [(c, "video", "own", float(sum(SCENE_DUR[s] for s in sim.seqs[c])), lineage) for c in sim.ids_own]
        + [(c, "video", "competitor", None, lineage) for c in sim.ids_comp],
    )
    _bulk(
        con,
        "asset_link",
        ["network", "ext_asset_id", "creative_id", "ad_ext_id"],
        [(SIM_NETWORK, c[:16], c, f"sim-ad-{c[:12]}") for c in sim.ids_own],
    )
    # số liệu tuần → 7 dòng ngày (tổng giữ nguyên)
    u = sim.units
    days = []
    for c, g, w, imps, inst, clk in zip(
        u["creative_id"], u["geo"], u["week"], u["impressions"], u["installs"], u["clicks"], strict=True
    ):
        q, rem = divmod(int(imps), 7)
        qc, rc = divmod(int(clk), 7)
        for d in range(7):
            im = q + (rem if d == 0 else 0)
            days.append(
                (
                    w + timedelta(days=d),
                    SIM_NETWORK,
                    f"sim-ad-{c[:12]}",
                    c,
                    g,
                    im * 8.0 / 1000,
                    im,
                    qc + (rc if d == 0 else 0),
                    float(inst) / 7,
                )
            )
    md = pd.DataFrame(
        days,
        columns=[
            "date",
            "network",
            "ad_ext_id",
            "creative_id",
            "geo",
            "spend",
            "impressions",
            "clicks",
            "installs",
        ],
    )
    con.register("_eco_sim_md", md)
    con.execute(
        "INSERT INTO metric_daily (date, network, ad_ext_id, creative_id, geo, spend, impressions, clicks, "
        "installs) SELECT * FROM _eco_sim_md ON CONFLICT DO NOTHING"
    )
    con.unregister("_eco_sim_md")
    cp = sim.competitor
    _bulk(
        con,
        "competitor_ad",
        [
            "source",
            "ext_id",
            "advertiser",
            "creative_id",
            "first_seen",
            "last_seen",
            "regions",
            "est_reach",
            "raw",
        ],
        [
            ("sim", e, "SimRival", c, f, la, list(r), float(er), json.dumps({"imitates": im}))
            for e, c, f, la, r, er, im in zip(
                cp["ext_id"],
                cp["creative_id"],
                cp["first_seen"],
                cp["last_seen"],
                cp["regions"],
                cp["est_reach"],
                cp["imitates"],
                strict=True,
            )
        ],
    )
    # cảnh / chữ / lời
    shots, ocr, asr = [], [], []
    for c in sim.ids_own:
        t = 0.0
        for k, s in enumerate(sim.seqs[c]):
            d = SCENE_DUR[s]
            shots.append((c, *SHOT_MODEL, k, t, t + d))
            if s in SCENE_TEXT:
                ocr.append((c, *SHOT_MODEL, k, t + 0.1, "TAP NOW", 0.9, 0.1, 0.8, 0.9, 0.9))
            if s in SCENE_SPEECH:
                asr.append((c, *SHOT_MODEL, k, t, t + d, "lời thoại", "en", 0.9))
            t += d
    _bulk(con, "shot", ["creative_id", "model", "model_version", "idx", "start_s", "end_s"], shots)
    _bulk(
        con,
        "ocr_box",
        ["creative_id", "model", "model_version", "idx", "t_s", "text", "confidence", "x0", "y0", "x1", "y1"],
        ocr,
    )
    _bulk(
        con,
        "asr_segment",
        ["creative_id", "model", "model_version", "idx", "start_s", "end_s", "text", "lang", "confidence"],
        asr,
    )
    # vector: [x, hằng lớn] ⇒ chuẩn hoá L2 gần như chỉ đổi thang (giữ hình học); shot quanh tâm loại cảnh
    dim = sc.dim + 1
    big = 30.0 * float(np.abs(sim.X).max() or 1.0)
    rows = [
        {
            "creative_id": c,
            "model": EMBED_MODEL[0],
            "model_version": EMBED_MODEL[1],
            "segment": "full",
            "vector": np.append(sim.X[i], big).astype(np.float32).tolist(),
        }
        for i, c in enumerate(sim.ids)
    ]
    rng = np.random.default_rng(sc.seed + 1)
    for c in sim.ids_own:
        for k, s in enumerate(sim.seqs[c]):
            v = sim.scene_centers[s] + rng.normal(0, 0.05, dim)
            rows.append(
                {
                    "creative_id": c,
                    "model": EMBED_MODEL[0],
                    "model_version": EMBED_MODEL[1],
                    "segment": f"shot_{k}",
                    "vector": v.astype(np.float32).tolist(),
                }
            )
    vectors.upsert(vdb, cfg.space.embed_space, rows, dim)
    # bản đồ 2D (PCA của x) ⇒ địa hình / motif
    sid = f"sp-sim-{key}"
    Xc = sim.X - sim.X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    xy = Xc @ vt[:2].T
    con.execute("UPDATE space_model SET is_current = false WHERE id <> ?", [sid])
    con.execute(
        "INSERT INTO space_model (id, method, embed_space, segment, embed_model, embed_model_version, "
        "pca_dim, n_fit, is_current) VALUES (?, 'pca', ?, ?, ?, ?, ?, ?, true) ON CONFLICT DO NOTHING",
        [sid, cfg.space.embed_space, cfg.space.segment, *EMBED_MODEL, sc.dim, len(sim.ids)],
    )
    _bulk(
        con,
        "space_point",
        ["space_id", "creative_id", "x", "y", "cluster", "is_fit"],
        [(sid, c, float(xy[i, 0]), float(xy[i, 1]), int(sim.motif[i]), True) for i, c in enumerate(sim.ids)],
    )
    run_id = f"eco-sim-{key}"
    con.execute("DELETE FROM model_run WHERE id = ?", [run_id])
    con.execute(
        "INSERT INTO model_run (id, kind, params, metrics, data_snapshot) VALUES (?, 'ecology_sim', ?, ?, ?)",
        [run_id, json.dumps(sim.truth, default=str), json.dumps({"n_units": len(u)}), key],
    )
    return {
        "run_id": run_id,
        "space_id": sid,
        "n_own": len(sim.ids_own),
        "n_competitor": len(sim.ids_comp),
        "n_units": len(u),
        "n_dead_truth": len(sim.truth["death"]),
        "weeks": [str(sim.weeks[0]), str(sim.weeks[-1])],
        "geos": sim.geos,
    }


def latest_truth(con) -> dict | None:
    r = con.execute(
        "SELECT params FROM model_run WHERE kind = 'ecology_sim' ORDER BY created_at DESC, id DESC LIMIT 1"
    ).fetchone()
    return json.loads(r[0]) if r else None
