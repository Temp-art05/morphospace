"""Cấu hình: mặc định < morphospace.toml < biến môi trường MS_*.

Bí mật (key API) chỉ đọc từ biến môi trường hoặc `.env`, không bao giờ nằm trong toml.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

CONFIG_FILE = "morphospace.toml"


@dataclass(frozen=True)
class Budget:
    monthly_usd: float = 50.0


@dataclass(frozen=True)
class Ingest:
    lookback_days: int = 3  # ghi đè số liệu mấy ngày gần nhất (mạng sửa số muộn)
    near_dup_max_distance: int = 6  # ngưỡng Hamming dHash để gợi ý gộp gần trùng
    default_since_days: int = 30  # lần kéo đầu tiên lùi bao nhiêu ngày
    http_max_retries: int = 5


@dataclass(frozen=True)
class Decide:
    """Ngưỡng giai đoạn/gợi ý (mặc định D-9, tham khảo UAtlas); đọc `[decide]` trong toml."""

    test_budget_cpi_multiple: float = 8  # test xong khi đã tiêu ≈ 8 × CPI mục tiêu
    learning_results_7d: int = 50  # < 50 kết quả/7 ngày ⇒ còn learning
    learning_window_days: int = 7
    budget_step_pct: float = 20  # đổi budget tối đa ±20 %/bước
    budget_min_gap_days: int = 3  # cách nhau ≥ 3 ngày
    test_max_age_days: int = 7  # campaign ≤ 7 ngày tuổi ⇒ test
    fatigue_cpi_ratio: float = 1.3  # CPI 7 ngày ≥ 1.3 × 7 ngày trước ⇒ mỏi
    fatigue_min_results: int = 20
    stopped_zero_spend_days: int = 3
    imps_per_user_d7: dict[str, float] = field(
        default_factory=lambda: {"*": 30.0}
    )  # geo → lượt hiển thị/người/7 ngày
    target_cpi: dict[str, float] = field(default_factory=dict)  # app → USD


@dataclass(frozen=True)
class Perceive:
    """Pipeline nhận thức (P2); đọc `[perceive]` trong toml."""

    backend: str = "local"  # local | api | fake — thiếu extra ⇒ khâu `unavailable`, không tự rơi về fake
    batch_size: int = 8
    hook_seconds: float = 3.0  # cửa sổ hook = max(hook_seconds, hết shot đầu)
    fps_body: float = 1.0  # khung/giây cho màu, embedding full
    fps_hook: float = 4.0  # khung/giây trong hook
    fps_shots: float = 4.0  # khung/giây cho tách cảnh histogram
    max_side: int = 384  # cạnh dài tối đa của khung đưa vào model
    color_k: int = 5
    kappa_threshold: float = 0.6  # trường tag có κ dưới ngưỡng ⇒ bỏ
    kappa_min_n: int = 30  # n (creative đo được) tối thiểu để κ được đổi trạng thái trường
    sam_concepts: tuple[str, ...] = ("person", "face", "hand", "phone", "text", "button")


@dataclass(frozen=True)
class Space:
    """Không gian + bản đồ (P3); đọc `[space]` trong toml, ghi đè bằng `MS_SPACE_<TÊN>`."""

    embed_space: str = "semantic"  # semantic | visual | multimodal (bảng LanceDB emb_<space>)
    segment: str = "full"
    pca_dim: int = 50  # số chiều embedding sau PCA (cũng là chiều để gom cụm)
    method: str = "umap"  # umap | pacmap | pca (chiếu 2D)
    n_neighbors: int = 15
    min_dist: float = 0.1
    seed: int = 42
    min_cluster_size: int = 5  # HDBSCAN
    knn_k: int = 10  # mật độ kNN
    axis_block_weight: float = 1.0  # trọng số cả khối 9 trục so với khối embedding
    axis_weights: dict[str, float] = field(default_factory=dict)  # trục → trọng số (mặc định 1.0)
    serve_host: str = "127.0.0.1"
    serve_port: int = 8765
    web_dist: str = "web/dist"  # tương đối gốc repo


class ConfigError(ValueError):
    """Giá trị cấu hình sai (nói rõ khoá nào)."""


LABEL_METRICS = ("ipm", "cpi", "roas_d7")
PREDICT_BACKENDS = ("lightgbm", "catboost", "sklearn")


@dataclass(frozen=True)
class Label:
    """Label v1 (P4, D-4); đọc `[label]`, `[label.min_spend]`, `[label.metric_by_objective]` trong toml."""

    rule_version: str = "v1"
    min_spend: dict[str, float] = field(default_factory=dict)  # network → USD/tuần; thiếu ⇒ default_min_spend
    default_min_spend: float = 20.0
    min_impressions: int = 1000  # IPM cần mẫu số đủ
    min_group_size: int = 3  # nhóm adset × tuần ít creative đủ ngưỡng hơn ⇒ bỏ
    top_frac: float = 0.2
    alpha: float = 0.05  # mức ý nghĩa của bootstrap "vượt trung vị nhóm"
    n_boot: int = 1000
    seed: int = 42
    # objective campaign (chữ thường) → ipm | cpi | roas_d7
    metric_by_objective: dict[str, str] = field(default_factory=dict)

    def spend_threshold(self, network: str) -> float:
        return float(self.min_spend.get(network, self.default_min_spend))


@dataclass(frozen=True)
class Predict:
    """Mô hình xếp hạng (P4); đọc `[predict]` trong toml."""

    backend: str = "lightgbm"  # lightgbm | catboost (extra predict) | sklearn (pointwise, dự phòng)
    pca_dim: int = 16
    test_frac: float = 0.3  # tỉ lệ tuần cuối làm test
    ks: tuple[int, ...] = (3, 5, 10)
    n_boot: int = 1000
    seed: int = 42
    num_leaves: int = 15
    n_estimators: int = 200
    learning_rate: float = 0.05
    min_child_samples: int = 5
    terrain_grid: int = 48
    terrain_bandwidth: float = 0.0  # 0 ⇒ tự chọn (Scott)


FATIGUE_METRICS = ("ipm", "ctr")
FATIGUE_AXES = ("days", "impressions")


@dataclass(frozen=True)
class Dynamics:
    """Động lực học + hệ gen (P6); đọc `[dynamics]` trong toml, ghi đè bằng `MS_DYNAMICS_<TÊN>`."""

    window_weeks: int = 8  # cửa sổ tính tăng trưởng vùng
    min_weeks: int = 3  # cụm có ít tuần hơn ⇒ insufficient
    min_cluster_spend: float = 50.0  # tổng spend cụm trong cửa sổ dưới ngưỡng ⇒ insufficient
    top_k: int = 5
    horizon_weeks: int = 2  # hồi cứu vùng nóng: cắt T = tuần cuối − horizon
    hot_min_growth: float = 0.03  # |tăng log-tỉ trọng/tuần| tối thiểu để gắn nóng/nguội (≈ 3 %/tuần)
    n_boot: int = 500
    seed: int = 42
    fatigue_n_boot: int = 100  # bootstrap/creative: mỗi lần là một curve_fit ⇒ giữ nhỏ (kho ~1 000 creative)
    fatigue_metric: str = "ipm"  # ipm | ctr
    fatigue_axis: str = "days"  # days | impressions (lượt hiển thị tích luỹ)
    fatigue_min_days: int = 7
    fatigue_min_impressions: int = 5000
    fatigue_end_ratio: float = 0.5  # hết hiệu quả khi dự báo < ratio × đỉnh khớp
    fatigue_horizon_days: int = 14  # "sắp nhàm" = hết trong N ngày
    fatigue_max_t: float = 180.0
    genome_lambda: float = 10.0  # độ kéo hệ số nút về cha
    genome_prior_strength: float = 20.0  # m của beta-binomial (win rate cụm)
    genome_ridge: float = 1.0  # ridge ở gốc


def _dynamics(raw: dict) -> Dynamics:
    kw = {}
    for k, default in vars(Dynamics()).items():
        v = os.environ.get(f"MS_DYNAMICS_{k.upper()}")
        v = raw.get(k) if v is None else v
        if v is not None:
            kw[k] = type(default)(v)
    d = Dynamics(**kw)
    if not 0 < d.fatigue_end_ratio < 1:
        raise ConfigError(f"[dynamics] fatigue_end_ratio phải trong (0, 1), nhận {d.fatigue_end_ratio}")
    if d.fatigue_axis not in FATIGUE_AXES:
        raise ConfigError(f"[dynamics] fatigue_axis phải là days | impressions, nhận {d.fatigue_axis!r}")
    if d.fatigue_metric not in FATIGUE_METRICS:
        raise ConfigError(f"[dynamics] fatigue_metric phải là ipm | ctr, nhận {d.fatigue_metric!r}")
    if d.min_weeks < 2 or d.window_weeks < d.min_weeks:
        raise ConfigError("[dynamics] cần min_weeks ≥ 2 và window_weeks ≥ min_weeks")
    if d.top_k < 1 or d.horizon_weeks < 1 or min(d.n_boot, d.fatigue_n_boot) < 1 or d.fatigue_min_days < 3:
        raise ConfigError(
            "[dynamics] top_k, horizon_weeks, n_boot, fatigue_n_boot phải ≥ 1; fatigue_min_days ≥ 3"
        )
    if d.genome_lambda < 0 or d.genome_prior_strength < 0 or d.genome_ridge < 0:
        raise ConfigError("[dynamics] genome_lambda, genome_prior_strength, genome_ridge phải ≥ 0")
    if d.hot_min_growth < 0:
        raise ConfigError("[dynamics] hot_min_growth phải ≥ 0")
    if d.fatigue_horizon_days < 1 or d.fatigue_max_t <= 0:
        raise ConfigError("[dynamics] fatigue_horizon_days ≥ 1, fatigue_max_t > 0")
    return d


ECOLOGY_METRICS = ("ipm", "ctr")
ECOLOGY_KERNELS = ("gaussian",)
ECOLOGY_PROXIES = ("days", "reach")


@dataclass(frozen=True)
class Ecology:
    """Sinh thái creative (P13); đọc `[ecology]` trong toml, ghi đè bằng `MS_ECOLOGY_<TÊN>`."""

    metric: str = "ipm"  # ipm | ctr — hiệu quả của đơn vị creative × geo × tuần
    kernel: str = "gaussian"  # nhân cạnh tranh theo khoảng cách
    ard: bool = False  # true ⇒ độ rộng riêng cho khối embedding và khối 9 trục
    pca_dim: int = 16  # số chiều embedding sau PCA cho khoảng cách cạnh tranh
    axes_weight: float = 1.0  # trọng số khối 9 trục so với khối embedding
    sigma_grid_n: int = 25  # số điểm lưới khi dò độ rộng nhân (profile likelihood)
    ridge: float = 1e-6  # phạt L2 rất nhẹ (tỉ lệ với tổng bình phương cột) — chỉ chống suy biến
    n_boot: int = 200  # bootstrap theo cụm creative cho khoảng tin cậy
    seed: int = 42
    min_impressions: int = 1000  # đơn vị creative × geo × tuần ít lượt hơn ⇒ bỏ
    min_weeks: int = 3  # creative ít tuần hơn ⇒ chẩn đoán "chưa đủ dữ liệu"
    competitor_proxy: str = "days"  # days (số ngày chạy) | reach (est_reach chia theo ngày)
    diagnose_share: float = 0.6  # phần giảm do một nguyên nhân ≥ ngưỡng mới gắn nhãn
    diagnose_min_decline: float = 0.15  # giảm (log) từ đỉnh tối thiểu để coi là "đang chết"
    grammar_order: int = 2  # n của n-gram thứ tự cảnh
    grammar_addk: float = 0.5  # làm mượt add-k
    grammar_codebook_k: int = 8  # số loại cảnh (KMeans trên embedding shot)
    grammar_cv_folds: int = 5
    n_mutations: int = 200  # số storyboard đột biến thử
    top_k: int = 10
    terrain_grid: int = 40  # lưới địa hình sinh thái trên bản đồ 2D
    branch_density_pct: float = 0.9  # motif đông (phân vị mật độ) mới xét phân nhánh
    branch_grad_tol: float = 0.04  # |∇|/độ cong (đơn vị σ) dưới ngưỡng ⇒ tâm motif là điểm kỳ dị


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"[ecology] giá trị bool sai: {v!r}")


def _ecology(raw: dict) -> Ecology:
    kw = {}
    for k, default in vars(Ecology()).items():
        v = os.environ.get(f"MS_ECOLOGY_{k.upper()}")
        v = raw.get(k) if v is None else v
        if v is None:
            continue
        kw[k] = _as_bool(v) if isinstance(default, bool) else type(default)(v)
    e = Ecology(**kw)
    if e.metric not in ECOLOGY_METRICS:
        raise ConfigError(f"[ecology] metric phải là ipm | ctr, nhận {e.metric!r}")
    if e.kernel not in ECOLOGY_KERNELS:
        raise ConfigError(f"[ecology] kernel phải là gaussian, nhận {e.kernel!r}")
    if e.competitor_proxy not in ECOLOGY_PROXIES:
        raise ConfigError(f"[ecology] competitor_proxy phải là days | reach, nhận {e.competitor_proxy!r}")
    for k in ("diagnose_share", "branch_density_pct"):
        if not 0 < getattr(e, k) < 1:
            raise ConfigError(f"[ecology] {k} phải trong (0, 1), nhận {getattr(e, k)}")
    if e.grammar_order < 1:
        raise ConfigError(f"[ecology] grammar_order phải ≥ 1, nhận {e.grammar_order}")
    for k in ("n_boot", "pca_dim", "top_k", "n_mutations", "grammar_codebook_k"):
        if getattr(e, k) < 1:
            raise ConfigError(f"[ecology] {k} phải ≥ 1, nhận {getattr(e, k)}")
    if e.min_weeks < 2:
        raise ConfigError(f"[ecology] min_weeks phải ≥ 2, nhận {e.min_weeks}")
    if e.sigma_grid_n < 5 or e.terrain_grid < 2 or e.grammar_cv_folds < 2:
        raise ConfigError("[ecology] sigma_grid_n ≥ 5, terrain_grid ≥ 2, grammar_cv_folds ≥ 2")
    if min(e.ridge, e.grammar_addk, e.diagnose_min_decline, e.axes_weight, e.branch_grad_tol) < 0:
        raise ConfigError("[ecology] ridge, grammar_addk, diagnose_min_decline, axes_weight phải ≥ 0")
    return e


CAUSAL_METRICS = ("ipm", "ctr")
CAUSAL_LEARNERS = ("hgb", "lgbm", "rf")
CAUSAL_ESTIMATORS = ("doubleml", "econml")
CAUSAL_EDITORS = ("fake", "flux2-klein-4b", "qwen-image-edit", "gemini-image")


@dataclass(frozen=True)
class Causal:
    """Nhân quả + đối chứng (P7); đọc `[causal]` trong toml, ghi đè bằng `MS_CAUSAL_<TÊN>`."""

    metric: str = "ipm"  # ipm | ctr — outcome của DML và chỉ số của thí nghiệm
    genre_level: int = 1  # dòng app = genre_path cắt tới mức này (game/puzzle/… → game)
    min_impressions: int = 1000  # đơn vị creative × adset × tuần ít lượt hơn ⇒ bỏ
    min_units: int = 200  # ít đơn vị hơn ⇒ insufficient
    min_clusters: int = 30  # ít creative (cụm) hơn ⇒ insufficient
    n_folds: int = 5
    n_rep: int = 1
    learner: str = "hgb"  # hgb | lgbm | rf (learner nuisance của DML)
    estimator: str = "doubleml"  # doubleml | econml (extra causal)
    seed: int = 42
    top_k: int = 5  # số cặp gợi ý mỗi trục
    min_lift: float = 0.1  # lift log tối thiểu đáng test
    editor: str = "fake"  # fake | flux2-klein-4b | qwen-image-edit | gemini-image
    leak_max: float = 0.05  # điểm rò > ngưỡng ⇒ cặp bị loại
    axis_tol: float = 0.05  # trục khác đổi ≤ ngưỡng thì không tính là rò
    feather_px: int = 3  # viền mềm (px) khi dán kết quả vào trong mask
    edit_usd: float = 0.05  # ước tính USD/ảnh cho API sửa ảnh (budget)
    prior_a: float = 1.0  # Beta(a, b) cho tỉ lệ install/click mỗi arm
    prior_b: float = 1.0
    prob_decide: float = 0.95  # P(B > A) ≥ ngưỡng (hoặc ≤ 1 − ngưỡng) ⇒ decided
    min_exp_impressions: int = 5000  # mỗi arm cần ≥ ngần này lượt mới quyết
    mc_draws: int = 20000
    prior_tau: float = 0.25  # sd prior DML = √(se² + τ²): nhiễu chưa đo không nằm trong se ⇒ A/B quyết (D-5)


def _causal(raw: dict) -> Causal:
    kw = {}
    for k, default in vars(Causal()).items():
        v = os.environ.get(f"MS_CAUSAL_{k.upper()}")
        v = raw.get(k) if v is None else v
        if v is None:
            continue
        try:
            kw[k] = type(default)(v)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"[causal] {k} sai kiểu: {v!r}") from e
    c = Causal(**kw)
    choices = {
        "metric": CAUSAL_METRICS, "learner": CAUSAL_LEARNERS, "estimator": CAUSAL_ESTIMATORS,
        "editor": CAUSAL_EDITORS,
    }  # fmt: skip
    for k, ok in choices.items():
        if getattr(c, k) not in ok:
            raise ConfigError(f"[causal] {k} phải là {' | '.join(ok)}, nhận {getattr(c, k)!r}")
    for k in ("leak_max", "axis_tol", "prob_decide"):
        if not 0 < getattr(c, k) < 1:
            raise ConfigError(f"[causal] {k} phải trong (0, 1), nhận {getattr(c, k)}")
    if c.prob_decide <= 0.5:
        raise ConfigError(f"[causal] prob_decide phải > 0.5, nhận {c.prob_decide}")
    if c.n_folds < 2 or c.n_rep < 1 or c.genre_level < 0 or c.top_k < 1 or c.mc_draws < 100:
        raise ConfigError("[causal] n_folds ≥ 2, n_rep ≥ 1, genre_level ≥ 0, top_k ≥ 1, mc_draws ≥ 100")
    if min(c.min_impressions, c.min_units, c.min_clusters, c.min_exp_impressions, c.feather_px) < 0:
        raise ConfigError("[causal] ngưỡng số lượng và feather_px phải ≥ 0")
    if c.prior_a <= 0 or c.prior_b <= 0 or c.edit_usd < 0 or c.min_lift < 0 or c.prior_tau < 0:
        raise ConfigError("[causal] prior_a, prior_b > 0; edit_usd, min_lift, prior_tau ≥ 0")
    return c


GENERATE_RANK_BY = ("mean", "lo")
GENERATE_BRIEF_BACKENDS = ("template", "claude")
GENERATE_IMAGE_BACKENDS = ("fake", "flux2-klein-4b", "qwen-image-edit", "gemini-image", "none")
BANDIT_METRICS = ("ipm", "ctr")


@dataclass(frozen=True)
class Generate:
    """Sinh vào vùng trống (P8); đọc `[generate]` trong toml, ghi đè bằng `MS_GENERATE_<TÊN>`."""

    n_points: int = 400  # số điểm ứng viên phủ không gian
    top_k: int = 10
    rank_by: str = "mean"  # mean | lo (thận trọng: cận dưới 95 %)
    min_sep: float = 0.5  # khoảng cách tối thiểu giữa hai vùng trả về (thang Z chuẩn hoá)
    seed: int = 42
    brief_backend: str = "template"  # template | claude (extra cloud, ANTHROPIC_API_KEY)
    brief_usd: float = 0.02  # ước tính USD/brief cho budget
    brief_max_tokens: int = 1200
    image_backend: str = "fake"  # fake | flux2-klein-4b | qwen-image-edit | gemini-image | none
    max_axes_edit: int = 2  # số trục ảnh được sửa trên ảnh mẫu
    min_score_pct: float = 0.0  # phân vị điểm P4 tối thiểu để vào hàng chờ


@dataclass(frozen=True)
class Bandit:
    """Bandit Thompson chia ngân sách test (P8); đọc `[bandit]`, ghi đè bằng `MS_BANDIT_<TÊN>`."""

    metric: str = "ipm"  # ipm = installs/impressions | ctr = clicks/impressions
    prior_strength: float = 2000.0  # số lượt hiển thị "giả" của prior từ điểm P4
    min_prior: float = 1e-5  # sàn tỉ lệ kỳ vọng của prior
    draws: int = 20000
    seed: int = 42
    min_share: float = 0.05  # sàn tỉ trọng ngân sách mỗi arm đang test
    max_arms: int = 8


def _section(cls, raw: dict, name: str):
    kw = {}
    for k, default in vars(cls()).items():
        v = os.environ.get(f"MS_{name.upper()}_{k.upper()}")
        v = raw.get(k) if v is None else v
        if v is None:
            continue
        try:
            kw[k] = type(default)(v)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"[{name}] {k} sai kiểu: {v!r}") from e
    return cls(**kw)


def _choices(obj, name: str, choices: dict) -> None:
    for k, ok in choices.items():
        if getattr(obj, k) not in ok:
            raise ConfigError(f"[{name}] {k} phải là {' | '.join(ok)}, nhận {getattr(obj, k)!r}")


def _generate(raw: dict) -> Generate:
    g = _section(Generate, raw, "generate")
    _choices(g, "generate", {"rank_by": GENERATE_RANK_BY, "brief_backend": GENERATE_BRIEF_BACKENDS,
                             "image_backend": GENERATE_IMAGE_BACKENDS})  # fmt: skip
    for k in ("n_points", "top_k", "brief_max_tokens"):
        if getattr(g, k) < 1:
            raise ConfigError(f"[generate] {k} phải ≥ 1, nhận {getattr(g, k)}")
    if not 0 <= g.min_score_pct <= 1:
        raise ConfigError(f"[generate] min_score_pct phải trong [0, 1], nhận {g.min_score_pct}")
    for k in ("min_sep", "brief_usd", "max_axes_edit"):
        if getattr(g, k) < 0:
            raise ConfigError(f"[generate] {k} phải ≥ 0, nhận {getattr(g, k)}")
    return g


def _bandit(raw: dict) -> Bandit:
    b = _section(Bandit, raw, "bandit")
    _choices(b, "bandit", {"metric": BANDIT_METRICS})
    if not 0 <= b.min_share < 1:
        raise ConfigError(f"[bandit] min_share phải trong [0, 1), nhận {b.min_share}")
    if b.prior_strength <= 0 or not 0 < b.min_prior < 1:
        raise ConfigError(f"[bandit] prior_strength > 0 và min_prior trong (0, 1), nhận {b.prior_strength}, "
                          f"{b.min_prior}")  # fmt: skip
    if b.max_arms < 2 or b.draws < 100:
        raise ConfigError(f"[bandit] max_arms ≥ 2, draws ≥ 100, nhận {b.max_arms}, {b.draws}")
    return b


@dataclass(frozen=True)
class Ua:
    """Ngân sách & geo (P11); đọc `[ua]`, ghi đè số bằng `MS_UA_<TÊN>`. Bước ±% và khoảng cách ngày đổi budget
    dùng `Decide.budget_step_pct` / `Decide.budget_min_gap_days` (một nguồn, D-9)."""

    curve_window_days: int = 90  # cửa sổ ngày khớp đường cong đáp ứng
    min_days: int = 21  # ít hơn ⇒ đường cong mượn hình dạng của nút cha (pooled)
    bootstrap: int = 200  # số lần bootstrap khối 7 ngày cho khoảng bất định
    seed: int = 42
    extrapolate_pct: float = 20  # vùng spend hợp lệ = [min, max × (1 + pct/100)] spend/ngày đã quan sát
    pool_sigma: float = 0.5  # độ rộng prior (log-tham số) quanh nút cha
    ci: float = 0.9  # mức khoảng bất định
    learning_step_pct: float = 0  # campaign đang learning: đổi budget tối đa bao nhiêu %
    alloc_step_usd: float = 1.0  # bước chia tham lam (USD/ngày)
    floor: dict[str, float] = field(default_factory=dict)  # campaign_ext_id → budget/ngày tối thiểu
    ceiling: dict[str, float] = field(default_factory=dict)  # campaign_ext_id → budget/ngày tối đa
    min_marginal_roas: float = 1.0  # objective revenue: thôi thêm tiền khi ROAS biên < ngưỡng
    max_marginal_cpi: dict[str, float] = field(default_factory=dict)  # app → USD (mặc định 1.5 × target_cpi)
    test_days: int = 7
    test_daily_cpi_multiple: float = 8  # budget/ngày giai đoạn test ≈ 8 × CPI mục tiêu
    stop_spend_cpi_multiple: float = 3  # spend ≥ 3 × CPI mục tiêu mà 0 install ⇒ dừng
    stop_cpi_ratio: float = 2  # hết test mà CPI ≥ 2 × mục tiêu ⇒ dừng (UAtlas pauseCpiFactor)
    scale_weeks: int = 4
    exp_alpha: float = 0.05
    exp_power: float = 0.8
    exp_pre_days: int = 28  # kỳ trước để chọn geo đối chứng
    exp_max_days: int = 42
    exp_n_controls: int = 5
    geo_competitor_weight: float = 0.1  # trọng số log1p(số quảng cáo đối thủ) trong điểm geo


def _ua(raw: dict) -> Ua:
    scalars = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    u = _section(Ua, scalars, "ua")
    maps = {}
    for k in ("floor", "ceiling", "max_marginal_cpi"):
        v = raw.get(k, {})
        if not isinstance(v, dict):
            raise ConfigError(f"[ua.{k}] phải là bảng khoá → số")
        try:
            maps[k] = {str(a): float(x) for a, x in v.items()}
        except (TypeError, ValueError) as e:
            raise ConfigError(f"[ua.{k}] giá trị phải là số: {v!r}") from e
        if any(x < 0 for x in maps[k].values()):
            raise ConfigError(f"[ua.{k}] giá trị phải ≥ 0")
    u = replace(u, **maps)
    for k in ("ci", "exp_alpha", "exp_power"):
        if not 0 < getattr(u, k) < 1:
            raise ConfigError(f"[ua] {k} phải trong (0, 1), nhận {getattr(u, k)}")
    for k in ("bootstrap", "curve_window_days", "test_days", "scale_weeks", "exp_pre_days", "exp_max_days",
              "exp_n_controls"):  # fmt: skip
        if getattr(u, k) < 1:
            raise ConfigError(f"[ua] {k} phải ≥ 1, nhận {getattr(u, k)}")
    if u.min_days < 7:
        raise ConfigError(f"[ua] min_days phải ≥ 7, nhận {u.min_days}")
    if u.alloc_step_usd <= 0 or u.pool_sigma <= 0:
        raise ConfigError("[ua] alloc_step_usd và pool_sigma phải > 0, nhận "
                          f"{u.alloc_step_usd}, {u.pool_sigma}")
    for k in ("extrapolate_pct", "learning_step_pct", "min_marginal_roas", "test_daily_cpi_multiple",
              "stop_spend_cpi_multiple", "stop_cpi_ratio", "geo_competitor_weight"):  # fmt: skip
        if getattr(u, k) < 0:
            raise ConfigError(f"[ua] {k} phải ≥ 0, nhận {getattr(u, k)}")
    return u


ALERT_KINDS = (
    "cpi_spike", "ctr_drop", "learning_limited", "ecpm_drop", "admob_drop", "tracking_zero", "spend_cap",
    "fatigue_soon",
)  # fmt: skip
SEVERITIES = ("low", "medium", "high", "critical")


@dataclass(frozen=True)
class Alerts:
    """Luật cảnh báo hằng ngày (P12); mặc định theo UAtlas (D-9).

    Đọc `[alerts]`, ghi đè số bằng `MS_ALERTS_<TÊN>`.
    """

    cpi_spike_ratio: float = 1.5  # CPI hôm nay > 1,5 × CPI 7 ngày trước
    cpi_spike_min_installs: int = 10
    ctr_drop_ratio: float = 0.7  # CTR 3 ngày gần nhất < 0,7 × 7 ngày trước đó
    ctr_min_impressions: int = 5000
    ecpm_drop_pct: float = 30  # eCPM / show rate giảm > 30 % so với ngày trước
    ecpm_min_impressions: int = 1000
    admob_drop_ratio: float = 0.1  # revenue AdMob < 0,1 × TB 7 ngày trước
    admob_min_avg7_usd: float = 1.0
    tracking_min_installs: int = 10  # tracking về 0 chỉ báo khi 7 ngày trước có ≥ 10 install
    spend_cap_pct: float = 90  # spend ngày ≥ 90 % budget ngày
    fatigue_days_ahead: int = 7  # creative có ngày hết hiệu quả (P6) trong ≤ 7 ngày
    reopen_hours: float = 6  # cảnh báo vừa đóng mà tái phát trong ≤ 6 giờ ⇒ mở lại (không tính mới)
    disabled: tuple[str, ...] = ()
    severity: dict[str, str] = field(default_factory=dict)  # kind → mức, ghi đè mặc định


@dataclass(frozen=True)
class Board:
    """Bảng quyết định tuần + sổ quyết định (P12); đọc `[board]`, ghi đè số bằng `MS_BOARD_<TÊN>`."""

    max_per_app: int = 10
    followup_days: tuple[int, ...] = (3, 7, 14)
    min_n: int = 10  # mẫu tối thiểu (install, hoặc click với CTR) mỗi cửa sổ, ít hơn ⇒ chưa kết luận
    ci: float = 0.9
    bootstrap: int = 500
    seed: int = 42
    prior_strength: float = 10  # số quan sát giả của prior khi hiệu chỉnh độ tin cậy
    data_wait_days: int = 7  # quá hạn follow-up bao nhiêu ngày mà vẫn thiếu số ⇒ no_data
    geo_top: int = 3  # số geo mới đưa lên bảng mỗi app
    reports_dir: str = "reports"  # tương đối data_dir
    kind_weight: dict[str, float] = field(default_factory=dict)  # kind → hệ số ưu tiên (mặc định 1)


def _split(raw: dict) -> tuple[dict, dict]:
    return ({k: v for k, v in raw.items() if not isinstance(v, dict | list)},
            {k: v for k, v in raw.items() if isinstance(v, dict | list)})  # fmt: skip


def _alerts(raw: dict) -> Alerts:
    scalars, rest = _split(raw)
    a = _section(Alerts, scalars, "alerts")
    disabled = tuple(str(x) for x in rest.get("disabled", ()))
    bad = [k for k in disabled if k not in ALERT_KINDS]
    if bad:
        raise ConfigError(f"[alerts] disabled có kind lạ {bad}; hợp lệ: {', '.join(ALERT_KINDS)}")
    sev = {str(k): str(v) for k, v in rest.get("severity", {}).items()}
    if any(k not in ALERT_KINDS or v not in SEVERITIES for k, v in sev.items()):
        raise ConfigError(f"[alerts.severity] kind phải thuộc {ALERT_KINDS}, mức thuộc {SEVERITIES}: {sev}")
    a = replace(a, disabled=disabled, severity=sev)
    if not 0 < a.ctr_drop_ratio < 1 or not 0 < a.admob_drop_ratio < 1:
        raise ConfigError(f"[alerts] ctr_drop_ratio, admob_drop_ratio phải trong (0, 1), nhận "
                          f"{a.ctr_drop_ratio}, "
                          f"{a.admob_drop_ratio}")  # fmt: skip
    if a.cpi_spike_ratio <= 1:
        raise ConfigError(f"[alerts] cpi_spike_ratio phải > 1, nhận {a.cpi_spike_ratio}")
    if not 0 < a.ecpm_drop_pct < 100 or not 0 < a.spend_cap_pct <= 200:
        raise ConfigError(f"[alerts] ecpm_drop_pct trong (0, 100), spend_cap_pct trong (0, 200], nhận "
                          f"{a.ecpm_drop_pct}, {a.spend_cap_pct}")  # fmt: skip
    for k in ("cpi_spike_min_installs", "ctr_min_impressions", "ecpm_min_impressions", "admob_min_avg7_usd",
              "tracking_min_installs", "fatigue_days_ahead", "reopen_hours"):  # fmt: skip
        if getattr(a, k) < 0:
            raise ConfigError(f"[alerts] {k} phải ≥ 0, nhận {getattr(a, k)}")
    return a


def _board(raw: dict) -> Board:
    scalars, rest = _split(raw)
    b = _section(Board, scalars, "board")
    try:
        days = tuple(int(x) for x in rest.get("followup_days", b.followup_days))
        weights = {str(k): float(v) for k, v in rest.get("kind_weight", {}).items()}
    except (TypeError, ValueError) as e:
        raise ConfigError(f"[board] followup_days / kind_weight phải là số: {e}") from e
    if not days or min(days) < 1:
        raise ConfigError(f"[board] followup_days phải là danh sách ngày ≥ 1, nhận {list(days)}")
    if any(v < 0 for v in weights.values()):
        raise ConfigError("[board.kind_weight] hệ số phải ≥ 0")
    b = replace(b, followup_days=tuple(sorted(set(days))), kind_weight=weights)
    if not 0 < b.ci < 1:
        raise ConfigError(f"[board] ci phải trong (0, 1), nhận {b.ci}")
    for k in ("max_per_app", "min_n", "bootstrap", "geo_top"):
        if getattr(b, k) < 1:
            raise ConfigError(f"[board] {k} phải ≥ 1, nhận {getattr(b, k)}")
    if b.prior_strength <= 0 or b.data_wait_days < 0:
        raise ConfigError(f"[board] prior_strength > 0, data_wait_days ≥ 0, nhận {b.prior_strength}, "
                          f"{b.data_wait_days}")  # fmt: skip
    return b


INTAKE_PROFILE_BACKENDS = ("fake", "claude")
INTAKE_SOURCES = ("diandian", "adlib", "similar")


@dataclass(frozen=True)
class Intake:
    """Nhập app → quy trình một nút (P14); đọc `[intake]` (+ `[intake.weights]`), ghi đè số/chuỗi bằng
    `MS_INTAKE_<TÊN>`."""

    countries: tuple[str, ...] = ("us",)  # country cho iTunes Lookup (mã store 2 chữ thường)
    max_screenshots: int = 6
    profile_backend: str = "fake"  # fake | claude (extra cloud, ANTHROPIC_API_KEY)
    profile_model: str = "claude-haiku-5-5"
    profile_model_escalate: str = "claude-sonnet-5-5"
    escalate_below: float = 0.5  # độ tin cậy genre_path dưới ngưỡng ⇒ gọi lại model lớn
    profile_usd: float = 0.03  # ước tính USD/lượt cho budget
    taxonomy: str = "config/taxonomy.yaml"  # tương đối root; không có ⇒ bản đóng gói
    candidates_top: int = 20
    weights: dict[str, float] = field(
        default_factory=lambda: {"diandian": 0.4, "adlib": 0.2, "similar": 0.4}
    )
    test_budget_usd: float = 500.0  # ngân sách test cho gợi ý phân bổ (cold-start)
    n_concepts: int = 8  # 5–10 concept trong gói
    packs_dir: str = "packs"  # tương đối data_dir


def _intake(raw: dict) -> Intake:
    scalars, rest = _split(raw)
    i = _section(Intake, {k: v for k, v in scalars.items() if k != "countries"}, "intake")
    countries = os.environ.get("MS_INTAKE_COUNTRIES") or raw.get("countries")  # env ghi đè toml
    if countries is not None:
        if isinstance(countries, str):
            countries = [x for x in countries.split(",") if x.strip()]
        i = replace(i, countries=tuple(str(x).strip().lower() for x in countries))
    try:
        w = {**Intake().weights, **{str(k): float(v) for k, v in rest.get("weights", {}).items()}}
    except (TypeError, ValueError) as e:
        raise ConfigError(f"[intake.weights] phải là số: {e}") from e
    if set(w) - set(INTAKE_SOURCES) or any(v < 0 for v in w.values()) or not sum(w.values()):
        raise ConfigError(f"[intake.weights] chỉ nhận {', '.join(INTAKE_SOURCES)}, số ≥ 0, tổng > 0: {w}")
    i = replace(i, weights=w)
    _choices(i, "intake", {"profile_backend": INTAKE_PROFILE_BACKENDS})
    if not 5 <= i.n_concepts <= 10:
        raise ConfigError(f"[intake] n_concepts phải trong 5–10, nhận {i.n_concepts}")
    if not 0 <= i.escalate_below <= 1:
        raise ConfigError(f"[intake] escalate_below phải trong [0, 1], nhận {i.escalate_below}")
    if i.max_screenshots < 1 or i.candidates_top < 1:
        raise ConfigError("[intake] max_screenshots, candidates_top phải ≥ 1")
    if i.profile_usd < 0 or i.test_budget_usd <= 0:
        raise ConfigError("[intake] profile_usd ≥ 0, test_budget_usd > 0")
    bad = [c for c in i.countries if len(c) != 2 or not c.isalpha()]
    if not i.countries or bad:
        raise ConfigError(f"[intake] countries phải là mã quốc gia 2 chữ, sai: {bad or 'rỗng'}")
    return i


EU_COUNTRIES: tuple[str, ...] = (
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT",
    "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
)  # fmt: skip
LONGEVITY_BACKENDS = ("lightgbm", "sklearn")


@dataclass(frozen=True)
class Longevity:
    """Nhãn tuổi thọ quảng cáo đối thủ + mô hình phụ (P5)."""

    bin_days: int = 7  # độ rộng khoảng của mô hình hazard rời rạc
    horizon_days: int = 90  # điểm = kỳ vọng số ngày sống trong horizon
    win_days: int = 30  # sống ≥ win_days ⇒ "thắng"
    right_grace_days: int = 2  # last_seen sát cuối khung quan sát ⇒ coi như còn chạy (kiểm duyệt phải)
    # Google TC: không có is_active, last_shown cập nhật trễ ⇒ dung sai riêng, rộng hơn (🖐 R-11)
    google_tc_right_grace_days: int = 7
    rule_version: str = "longevity-v1"
    backend: str = "lightgbm"  # lightgbm | sklearn
    test_frac: float = 0.25  # tỉ lệ ad mới nhất (theo first_seen) làm test
    seed: int = 42


@dataclass(frozen=True)
class Competitor:
    """Creative đối thủ (P5); đọc `[competitor]` + các bảng con trong toml. Key API chỉ ở `.env`."""

    countries: tuple[str, ...] = (*EU_COUNTRIES, "TR")
    window_days: int = 180  # lần kéo đầu lùi bao nhiêu ngày
    lookback_days: int = 3  # kéo lại mấy ngày gần nhất (ad còn chạy cập nhật last_seen)
    meta_page_ids: tuple[str, ...] = ()
    meta_search_terms: tuple[str, ...] = ()
    tiktok_advertiser_ids: tuple[str, ...] = ()
    tiktok_keywords: tuple[str, ...] = ()
    google_advertiser_ids: tuple[str, ...] = ()
    google_max_bytes_per_query: int = 20 * 1024**3
    diandian_column_map: dict[str, list[str]] = field(default_factory=dict)  # trường → thêm tên cột
    longevity: Longevity = field(default_factory=Longevity)


def _competitor(raw: dict) -> Competitor:
    def strs(v, key) -> tuple[str, ...]:
        if isinstance(v, str) or not isinstance(v, list | tuple):
            raise ConfigError(f"[competitor] {key} phải là danh sách chuỗi")
        return tuple(str(x) for x in v)

    kw: dict = {}
    if "countries" in raw:
        kw["countries"] = tuple(c.upper() for c in strs(raw["countries"], "countries"))
    for k in ("window_days", "lookback_days"):
        if k in raw:
            kw[k] = int(raw[k])
    sub = {
        "meta_library": {"page_ids": "meta_page_ids", "search_terms": "meta_search_terms"},
        "tiktok_ccapi": {"advertiser_ids": "tiktok_advertiser_ids", "keywords": "tiktok_keywords"},
        "google_tc": {"advertiser_ids": "google_advertiser_ids"},
    }
    for sec, keys in sub.items():
        for k, attr in keys.items():
            if k in raw.get(sec, {}):
                kw[attr] = strs(raw[sec][k], f"{sec}.{k}")
    if "max_bytes_per_query" in raw.get("google_tc", {}):
        kw["google_max_bytes_per_query"] = int(raw["google_tc"]["max_bytes_per_query"])
    cmap = raw.get("diandian", {}).get("column_map", {})
    kw["diandian_column_map"] = {
        str(f): [str(v)] if isinstance(v, str) else [str(x) for x in v] for f, v in cmap.items()
    }
    lraw = raw.get("longevity", {})
    lkw = {k: type(d)(lraw[k]) for k, d in vars(Longevity()).items() if k in lraw}
    if v := os.environ.get("MS_LONGEVITY_BACKEND"):
        lkw["backend"] = v
    lon = Longevity(**lkw)
    if lon.backend not in LONGEVITY_BACKENDS:
        raise ConfigError(f"[competitor.longevity] backend phải là lightgbm | sklearn, nhận {lon.backend!r}")
    if not 0 < lon.test_frac < 1:
        raise ConfigError(f"[competitor.longevity] test_frac phải trong (0, 1), nhận {lon.test_frac}")
    grace = min(lon.right_grace_days, lon.google_tc_right_grace_days)
    if lon.bin_days < 1 or lon.horizon_days < lon.bin_days or lon.win_days < 1 or grace < 0:
        raise ConfigError("[competitor.longevity] cần bin_days ≥ 1, horizon_days ≥ bin_days, win_days ≥ 1")
    c = Competitor(**kw, longevity=lon)
    if c.window_days < 1 or c.lookback_days < 0 or c.google_max_bytes_per_query < 1:
        raise ConfigError("[competitor] window_days ≥ 1, lookback_days ≥ 0, max_bytes_per_query ≥ 1")
    bad = [x for x in c.countries if len(x) != 2 or not x.isalpha()]
    if bad:
        raise ConfigError(f"[competitor] countries phải là mã ISO alpha-2, sai: {bad}")
    return c


def _label(raw: dict) -> Label:
    kw: dict = {}
    for k, default in vars(Label()).items():
        if k not in raw:
            continue
        v = raw[k]
        if k == "min_spend":
            kw[k] = {str(n): float(x) for n, x in v.items()}
        elif k == "metric_by_objective":
            kw[k] = {str(o).lower(): str(m).lower() for o, m in v.items()}
        else:
            kw[k] = type(default)(v)
    lab = Label(**kw)
    if not 0 < lab.top_frac < 1:
        raise ConfigError(f"[label] top_frac phải trong (0, 1), nhận {lab.top_frac}")
    if not 0 < lab.alpha < 1:
        raise ConfigError(f"[label] alpha phải trong (0, 1), nhận {lab.alpha}")
    if lab.min_group_size < 2 or lab.n_boot < 1:
        raise ConfigError("[label] min_group_size phải ≥ 2 và n_boot ≥ 1")
    bad = {m for m in lab.metric_by_objective.values() if m not in LABEL_METRICS}
    if bad:
        ok = ", ".join(LABEL_METRICS)
        raise ConfigError(f"[label.metric_by_objective] chỉ nhận {ok}, nhận {sorted(bad)}")
    return lab


def _predict(raw: dict) -> Predict:
    kw: dict = {}
    for k, default in vars(Predict()).items():
        v = os.environ.get(f"MS_PREDICT_{k.upper()}") if not isinstance(default, tuple) else None
        if v is None:
            v = raw.get(k)
        if v is None:
            continue
        kw[k] = tuple(int(x) for x in v) if isinstance(default, tuple) else type(default)(v)
    p = Predict(**kw)
    if p.backend not in PREDICT_BACKENDS:
        raise ConfigError(f"[predict] backend phải là {' | '.join(PREDICT_BACKENDS)}, nhận {p.backend!r}")
    if not 0 < p.test_frac < 1:
        raise ConfigError(f"[predict] test_frac phải trong (0, 1), nhận {p.test_frac}")
    if not p.ks or min(p.ks) < 1 or p.pca_dim < 1 or p.terrain_grid < 2:
        raise ConfigError("[predict] ks phải ≥ 1, pca_dim ≥ 1, terrain_grid ≥ 2")
    return p


def _space(raw: dict) -> Space:
    kw = {}
    for k, default in vars(Space()).items():
        v = os.environ.get(f"MS_SPACE_{k.upper()}") if not isinstance(default, dict) else None
        if v is None:
            v = raw.get(k)
        if v is None:
            continue
        kw[k] = {str(a): float(w) for a, w in v.items()} if isinstance(default, dict) else type(default)(v)
    return Space(**kw)


def _perceive(raw: dict) -> Perceive:
    d = Perceive()
    kw = {}
    for k, default in vars(d).items():
        if k in raw:
            kw[k] = tuple(str(x) for x in raw[k]) if isinstance(default, tuple) else type(default)(raw[k])
    return Perceive(**kw)


def _decide(raw: dict) -> Decide:
    d = Decide()
    kw = {}
    for k, default in vars(d).items():
        if k not in raw:
            continue
        v = raw[k]
        kw[k] = {str(g): float(x) for g, x in v.items()} if isinstance(default, dict) else type(default)(v)
    return Decide(**kw)


@dataclass(frozen=True)
class Config:
    root: Path
    data_dir: Path
    models_cache: Path
    min_free_gb: float = 15.0
    budget: Budget = field(default_factory=Budget)
    ingest: Ingest = field(default_factory=Ingest)
    decide: Decide = field(default_factory=Decide)
    perceive: Perceive = field(default_factory=Perceive)
    space: Space = field(default_factory=Space)
    label: Label = field(default_factory=Label)
    predict: Predict = field(default_factory=Predict)
    competitor: Competitor = field(default_factory=Competitor)
    dynamics: Dynamics = field(default_factory=Dynamics)
    ecology: Ecology = field(default_factory=Ecology)
    causal: Causal = field(default_factory=Causal)
    generate: Generate = field(default_factory=Generate)
    bandit: Bandit = field(default_factory=Bandit)
    ua: Ua = field(default_factory=Ua)
    alerts: Alerts = field(default_factory=Alerts)
    board: Board = field(default_factory=Board)
    intake: Intake = field(default_factory=Intake)
    domain: str = "ua_app"  # P9: lĩnh vực của kho này (chọn bằng tham số `load(domain=…)`, không env)
    domains: dict[str, dict] = field(default_factory=dict)  # `[domains.<tên>]` thô; domain tự đọc

    @property
    def db_path(self) -> Path:
        return self.data_dir / "morphospace.duckdb"

    @property
    def reports_dir(self) -> Path:
        p = Path(self.board.reports_dir)
        return p if p.is_absolute() else self.data_dir / p

    @property
    def packs_dir(self) -> Path:
        p = Path(self.intake.packs_dir)
        return p if p.is_absolute() else self.data_dir / p

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"


def load_dotenv(root: Path) -> None:
    """Nạp `.env` (KEY=VALUE) vào os.environ, không ghi đè biến đã có."""
    env = root / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load(root: Path | None = None, domain: str | None = None) -> Config:
    """Đọc cấu hình. `domain` None/`ua_app` ⇒ kho gốc như cũ; domain khác ⇒ `data_dir/domains/<tên>`
    (kho tách theo domain, D9-1; `models_cache` vẫn dùng chung). Domain lạ ⇒ `DomainError`."""
    if domain is not None and domain != "ua_app":
        from morphospace import domains as _domains

        _domains.get(domain)
    root = Path(root or os.environ.get("MS_ROOT") or Path.cwd()).resolve()
    load_dotenv(root)
    raw: dict = {}
    f = root / CONFIG_FILE
    if f.is_file():
        raw = tomllib.loads(f.read_text())
    store = raw.get("store", {})
    data_dir = Path(os.environ.get("MS_DATA_DIR") or store.get("data_dir") or root / "data")
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    models_cache = Path(
        os.environ.get("MS_MODELS_CACHE") or store.get("models_cache") or data_dir / "models_cache"
    )
    if domain is not None and domain != "ua_app":
        data_dir = data_dir / "domains" / domain
    min_free = float(os.environ.get("MS_MIN_FREE_GB") or store.get("min_free_gb", 15.0))
    budget = Budget(
        monthly_usd=float(os.environ.get("MS_BUDGET_USD") or raw.get("budget", {}).get("monthly_usd", 50.0))
    )
    ing = raw.get("ingest", {})
    ingest = Ingest(
        **{
            k: int(os.environ.get(f"MS_INGEST_{k.upper()}") or ing.get(k, default))
            for k, default in vars(Ingest()).items()
        }
    )
    return Config(
        root=root,
        data_dir=data_dir,
        models_cache=models_cache,
        min_free_gb=min_free,
        budget=budget,
        ingest=ingest,
        decide=_decide(raw.get("decide", {})),
        perceive=_perceive(raw.get("perceive", {})),
        space=_space(raw.get("space", {})),
        label=_label(raw.get("label", {})),
        predict=_predict(raw.get("predict", {})),
        competitor=_competitor(raw.get("competitor", {})),
        dynamics=_dynamics(raw.get("dynamics", {})),
        ecology=_ecology(raw.get("ecology", {})),
        causal=_causal(raw.get("causal", {})),
        generate=_generate(raw.get("generate", {})),
        bandit=_bandit(raw.get("bandit", {})),
        ua=_ua(raw.get("ua", {})),
        alerts=_alerts(raw.get("alerts", {})),
        board=_board(raw.get("board", {})),
        intake=_intake(raw.get("intake", {})),
        domain=domain or "ua_app",
        domains={k: v for k, v in raw.get("domains", {}).items() if isinstance(v, dict)},
    )
