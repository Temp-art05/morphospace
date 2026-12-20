"""Frame train/score của domain `store_listing` cho `predict.features.FeaturePipeline`.

network = store (play|ios), geo = {locale: 1.0}, genre_path từ bảng `app` nếu app đã nhập (P14),
team_rank NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from morphospace.domains.store_listing.axes import AXES_SET


def _genres(con) -> dict[str, str]:
    return dict(con.execute("SELECT id, coalesce(nullif(genre_path, ''), category) FROM app").fetchall())


def load_train_frame(con, vdb, cfg, rule_version: str, *, genre_prefix: str | None = None) -> pd.DataFrame:
    from morphospace.predict.features import attach_creative_features

    df = con.execute(
        "SELECT creative_id, context, week, network, adset_ext_id, app_id, rank_pct, is_win, team_rank, "
        "value FROM label WHERE rule_version = ? AND week IS NOT NULL ORDER BY week, context, creative_id",
        [rule_version],
    ).df()
    if df.empty:
        return df
    df["week"] = pd.to_datetime(df["week"]).dt.date
    g = _genres(con)
    df["genre_path"] = [g.get(a) for a in df["app_id"]]
    if genre_prefix:
        df = df[df["genre_path"].fillna("").str.startswith(genre_prefix)].reset_index(drop=True)
        if df.empty:
            return df
    df["geo"] = [{ctx.rsplit(":", 1)[-1]: 1.0} for ctx in df["context"]]
    df["team_rank"] = np.nan
    return attach_creative_features(df, cfg, con, vdb, AXES_SET)


def load_score_frame(con, vdb, cfg, *, creative_ids: list[str] | None = None) -> pd.DataFrame:
    from morphospace.predict.features import _embeddings, attach_creative_features

    if creative_ids is None:
        emb, _ = _embeddings(cfg, con, vdb, AXES_SET)
        with_axes = {r[0] for r in con.execute(
            "SELECT DISTINCT creative_id FROM axis_value WHERE formula_version = ?", [AXES_SET.version]
        ).fetchall()}  # fmt: skip
        ids = sorted(set(emb) | with_axes)
    else:
        ids = sorted(set(creative_ids))
    df = pd.DataFrame({"creative_id": ids})
    if df.empty:
        return df
    main: dict[str, tuple] = {}
    for cid, store, app, loc in con.execute(
        "SELECT creative_id, store, app_id, locale FROM listing_metric GROUP BY ALL "
        "ORDER BY creative_id, sum(visitors) DESC, store, app_id, locale"
    ).fetchall():
        main.setdefault(cid, (store, app, loc))
    g = _genres(con)
    df["network"] = [main.get(c, ("unknown", None, None))[0] for c in ids]
    df["app_id"] = [main.get(c, (None, None, None))[1] for c in ids]
    df["genre_path"] = [g.get(a) for a in df["app_id"]]
    df["geo"] = [{main[c][2]: 1.0} if c in main and main[c][2] else {} for c in ids]
    df["context"] = ""
    df["week"] = None
    for col in ("rank_pct", "team_rank"):
        df[col] = np.nan
    df["is_win"] = False
    return attach_creative_features(df, cfg, con, vdb, AXES_SET)
