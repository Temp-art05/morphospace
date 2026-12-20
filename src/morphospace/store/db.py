"""Kho quan hệ (DuckDB) với migration đánh số.

Thêm migration: nối một chuỗi SQL mới vào MIGRATIONS. Không sửa migration đã phát hành.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

MIGRATIONS: list[str] = [
    # 1: schema lõi (plan mục 4)
    """
    CREATE TABLE app (
        id VARCHAR PRIMARY KEY, name VARCHAR, store_id VARCHAR, platform VARCHAR,
        category VARCHAR, genre_path VARCHAR
    );
    CREATE TABLE ad_entity (
        network VARCHAR, kind VARCHAR, ext_id VARCHAR, parent_ext_id VARCHAR, app_id VARCHAR,
        name VARCHAR, status VARCHAR, objective VARCHAR, raw JSON,
        first_seen TIMESTAMP DEFAULT now(), last_seen TIMESTAMP DEFAULT now(),
        PRIMARY KEY (network, kind, ext_id)
    );
    CREATE TABLE creative (
        id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, mime VARCHAR, bytes BIGINT,
        width INTEGER, height INTEGER, duration_s DOUBLE,
        source VARCHAR NOT NULL, parent_id VARCHAR, lineage JSON,
        created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE asset_link (
        network VARCHAR, ext_asset_id VARCHAR, creative_id VARCHAR, ad_ext_id VARCHAR,
        PRIMARY KEY (network, ext_asset_id, ad_ext_id)
    );
    CREATE TABLE metric_daily (
        date DATE, network VARCHAR, ad_ext_id VARCHAR, creative_id VARCHAR, geo VARCHAR,
        spend DOUBLE, impressions BIGINT, clicks BIGINT, installs DOUBLE,
        video_p25 BIGINT, video_p50 BIGINT, video_p75 BIGINT, video_p100 BIGINT, hold_2s BIGINT,
        revenue_d0 DOUBLE, revenue_d7 DOUBLE, extra JSON,
        PRIMARY KEY (date, network, ad_ext_id, geo)
    );
    CREATE TABLE tag (
        creative_id VARCHAR, field VARCHAR, value VARCHAR, confidence DOUBLE,
        source VARCHAR NOT NULL CHECK (source IN ('declared', 'inferred')),
        model VARCHAR, model_version VARCHAR, segment VARCHAR DEFAULT 'full',
        created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE axis_value (
        creative_id VARCHAR, axis VARCHAR, value DOUBLE, formula_version VARCHAR,
        PRIMARY KEY (creative_id, axis, formula_version)
    );
    CREATE TABLE label (
        creative_id VARCHAR, context VARCHAR, metric VARCHAR, rank_pct DOUBLE, is_win BOOLEAN,
        rule_version VARCHAR, PRIMARY KEY (creative_id, context, metric, rule_version)
    );
    CREATE TABLE competitor_ad (
        source VARCHAR, ext_id VARCHAR, advertiser VARCHAR, app_store_id VARCHAR, creative_id VARCHAR,
        first_seen DATE, last_seen DATE, regions VARCHAR[], est_reach DOUBLE, raw JSON,
        PRIMARY KEY (source, ext_id)
    );
    CREATE TABLE experiment (
        id VARCHAR PRIMARY KEY, network VARCHAR, type VARCHAR, hypothesis VARCHAR, axis VARCHAR,
        arms JSON, status VARCHAR, result JSON, created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE cf_pair (
        base_id VARCHAR, edited_id VARCHAR, axis VARCHAR, delta VARCHAR, leak_score DOUBLE,
        experiment_id VARCHAR, PRIMARY KEY (base_id, edited_id)
    );
    CREATE TABLE candidate (
        id VARCHAR PRIMARY KEY, region_id VARCHAR, brief VARCHAR, prompt VARCHAR, creative_id VARCHAR,
        predicted_score DOUBLE, status VARCHAR, created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE model_run (
        id VARCHAR PRIMARY KEY, kind VARCHAR, params JSON, metrics JSON, data_snapshot VARCHAR,
        created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE api_cost (
        ts TIMESTAMP DEFAULT now(), provider VARCHAR, model VARCHAR, purpose VARCHAR,
        usd DOUBLE NOT NULL, units JSON
    );
    """,
    # 2: thu thập dữ liệu của mình (P1): con trỏ tăng dần, creative set, YouTube, hash gần trùng
    """
    ALTER TABLE metric_daily ALTER geo SET DEFAULT 'ALL';
    CREATE TABLE sync_state (
        network VARCHAR, account_id VARCHAR, stream VARCHAR,
        cursor VARCHAR, last_run TIMESTAMP, last_status VARCHAR, rows_last INTEGER,
        PRIMARY KEY (network, account_id, stream)
    );
    CREATE TABLE creative_set (
        network VARCHAR, ext_id VARCHAR, name VARCHAR, app_id VARCHAR, raw JSON,
        first_seen TIMESTAMP DEFAULT now(), last_seen TIMESTAMP DEFAULT now(),
        PRIMARY KEY (network, ext_id)
    );
    CREATE TABLE creative_set_member (
        network VARCHAR, set_ext_id VARCHAR, creative_id VARCHAR, ext_asset_id VARCHAR,
        PRIMARY KEY (network, set_ext_id, creative_id)
    );
    CREATE TABLE external_video (
        network VARCHAR, ext_asset_id VARCHAR, provider VARCHAR, video_ref VARCHAR, ad_ext_id VARCHAR,
        PRIMARY KEY (network, ext_asset_id, ad_ext_id)
    );
    CREATE TABLE creative_hash (
        creative_id VARCHAR, algo VARCHAR, hash UBIGINT, PRIMARY KEY (creative_id, algo)
    );
    CREATE TABLE merge_suggestion (
        a_id VARCHAR, b_id VARCHAR, algo VARCHAR, distance INTEGER, status VARCHAR DEFAULT 'pending',
        created_at TIMESTAMP DEFAULT now(), PRIMARY KEY (a_id, b_id, algo)
    );
    CREATE TABLE ingest_error (
        run_at TIMESTAMP DEFAULT now(), network VARCHAR, stream VARCHAR, ref VARCHAR, message VARCHAR
    );
    """,
    # 3: cấu hình campaign + log thay đổi + số theo geo + revenue không MMP (P10)
    """
    CREATE TABLE config_snapshot (
        date DATE, network VARCHAR, level VARCHAR CHECK (level IN ('campaign', 'adset', 'ad')), ext_id
        VARCHAR,
        account_id VARCHAR, parent_ext_id VARCHAR, app_id VARCHAR, currency VARCHAR,
        budget DOUBLE, budget_type VARCHAR, bid_strategy VARCHAR, bid_amount DOUBLE, optimization_goal
        VARCHAR,
        geos VARCHAR[], audience_type VARCHAR, placements VARCHAR[], schedule JSON, status VARCHAR,
        learning_status VARCHAR, stage VARCHAR, raw JSON, taken_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (date, network, level, ext_id)
    );
    CREATE TABLE change_event (
        event_key VARCHAR PRIMARY KEY, network VARCHAR, level VARCHAR, ext_id VARCHAR, event_time TIMESTAMP,
        actor VARCHAR, type VARCHAR, field VARCHAR, old VARCHAR, new VARCHAR,
        source VARCHAR CHECK (source IN ('api', 'diff')), raw JSON
    );
    CREATE TABLE campaign_geo_daily (
        date DATE, network VARCHAR, campaign_ext_id VARCHAR, geo VARCHAR,
        spend DOUBLE, impressions BIGINT, clicks BIGINT, installs DOUBLE, conversion_value DOUBLE,
        currency VARCHAR, extra JSON,
        PRIMARY KEY (date, network, campaign_ext_id, geo)
    );
    CREATE TABLE revenue_daily (
        date DATE, app_id VARCHAR, geo VARCHAR,
        source VARCHAR CHECK (source IN ('admob', 'platform', 'skan', 'firebase', 'manual')),
        network VARCHAR DEFAULT '', campaign_ext_id VARCHAR DEFAULT '',
        revenue_usd DOUBLE, impressions BIGINT, ad_requests BIGINT, matched BIGINT, extra JSON,
        PRIMARY KEY (date, app_id, geo, source, network, campaign_ext_id)
    );
    CREATE TABLE fx_rate (date DATE, currency VARCHAR, usd DOUBLE, PRIMARY KEY (date, currency));
    CREATE TABLE app_alias (source VARCHAR, ext_app_id VARCHAR, app_id VARCHAR, PRIMARY KEY (source,
    ext_app_id));
    """,
    # 4: nhận thức (P2): cache khâu, shot/OCR/ASR, đặc trưng số, độ đồng thuận tag, bench OCR/ASR
    """
    CREATE TABLE perceive_run (
        creative_id VARCHAR, stage VARCHAR, model VARCHAR, model_version VARCHAR,
        status VARCHAR CHECK (status IN ('done', 'failed', 'skipped', 'unavailable')),
        output JSON, error VARCHAR, duration_ms INTEGER, created_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (creative_id, stage, model, model_version)
    );
    CREATE TABLE shot (
        creative_id VARCHAR, model VARCHAR, model_version VARCHAR, idx INTEGER, start_s DOUBLE, end_s DOUBLE,
        PRIMARY KEY (creative_id, model, model_version, idx)
    );
    CREATE TABLE ocr_box (
        creative_id VARCHAR, model VARCHAR, model_version VARCHAR, idx INTEGER, t_s DOUBLE,
        text VARCHAR, confidence DOUBLE, x0 DOUBLE, y0 DOUBLE, x1 DOUBLE, y1 DOUBLE,
        PRIMARY KEY (creative_id, model, model_version, idx)
    );
    CREATE TABLE asr_segment (
        creative_id VARCHAR, model VARCHAR, model_version VARCHAR, idx INTEGER,
        start_s DOUBLE, end_s DOUBLE, text VARCHAR, lang VARCHAR, confidence DOUBLE,
        PRIMARY KEY (creative_id, model, model_version, idx)
    );
    CREATE TABLE perceive_feature (
        creative_id VARCHAR, name VARCHAR, segment VARCHAR DEFAULT 'full', value DOUBLE, value_json JSON,
        stage VARCHAR, model VARCHAR, model_version VARCHAR,
        PRIMARY KEY (creative_id, name, segment, model, model_version)
    );
    CREATE TABLE tag_agreement (
        run_id VARCHAR, field VARCHAR, segment VARCHAR, n INTEGER, kappa DOUBLE, agree_pct DOUBLE,
        ref_model VARCHAR, api_model VARCHAR, created_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (run_id, field, segment)
    );
    CREATE TABLE tag_field_status (
        field VARCHAR, segment VARCHAR, status VARCHAR CHECK (status IN ('active', 'dropped')), kappa DOUBLE,
        run_id VARCHAR, updated_at TIMESTAMP DEFAULT now(), PRIMARY KEY (field, segment)
    );
    CREATE TABLE bench_result (
        run_id VARCHAR, task VARCHAR CHECK (task IN ('ocr', 'asr')), model VARCHAR, model_version VARCHAR,
        item VARCHAR, ref VARCHAR, hyp VARCHAR, cer DOUBLE, wer DOUBLE, PRIMARY KEY (run_id, item)
    );
    """,
    # 5: không gian và bản đồ (P3): trục có lý do/đầu vào; mô hình chiếu, điểm 2D, cụm
    """
    ALTER TABLE axis_value ADD COLUMN reason VARCHAR;
    ALTER TABLE axis_value ADD COLUMN inputs JSON;
    ALTER TABLE axis_value ADD COLUMN computed_at TIMESTAMP DEFAULT now();
    CREATE TABLE space_model (
        id VARCHAR PRIMARY KEY, model_run_id VARCHAR, method VARCHAR, embed_space VARCHAR, segment VARCHAR,
        embed_model VARCHAR, embed_model_version VARCHAR, axes_version VARCHAR, pca_dim INTEGER,
        params JSON, n_fit INTEGER, artifact_dir VARCHAR, is_current BOOLEAN,
        created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE space_point (
        space_id VARCHAR, creative_id VARCHAR, x DOUBLE, y DOUBLE, cluster INTEGER, density DOUBLE,
        knn_dist DOUBLE, is_fit BOOLEAN, created_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (space_id, creative_id)
    );
    CREATE TABLE space_cluster (
        space_id VARCHAR, cluster INTEGER, size INTEGER, cx DOUBLE, cy DOUBLE, summary JSON,
        PRIMARY KEY (space_id, cluster)
    );
    """,
    # 6: nhãn và dự báo (P4): cột tách của label, điểm dự báo, lưới địa hình trên bản đồ
    """
    ALTER TABLE label ADD COLUMN app_id VARCHAR;
    ALTER TABLE label ADD COLUMN network VARCHAR;
    ALTER TABLE label ADD COLUMN adset_ext_id VARCHAR;
    ALTER TABLE label ADD COLUMN week DATE;
    ALTER TABLE label ADD COLUMN value DOUBLE;
    ALTER TABLE label ADD COLUMN spend DOUBLE;
    ALTER TABLE label ADD COLUMN group_n INTEGER;
    ALTER TABLE label ADD COLUMN p_value DOUBLE;
    ALTER TABLE label ADD COLUMN team_rank DOUBLE;
    ALTER TABLE label ADD COLUMN created_at TIMESTAMP DEFAULT now();
    CREATE TABLE prediction (
        model_run_id VARCHAR, creative_id VARCHAR, context VARCHAR, score DOUBLE,
        created_at TIMESTAMP DEFAULT now(), PRIMARY KEY (model_run_id, creative_id, context)
    );
    CREATE TABLE terrain (
        model_run_id VARCHAR, space_id VARCHAR, gx INTEGER, gy INTEGER, x DOUBLE, y DOUBLE,
        score DOUBLE, support DOUBLE, PRIMARY KEY (model_run_id, space_id, gx, gy)
    );
    """,
    # 7: đối thủ (P5): cột chuẩn hoá của competitor_ad, khung quan sát, nhãn tuổi thọ có kiểm duyệt
    """
    ALTER TABLE competitor_ad ADD COLUMN ad_format VARCHAR;
    ALTER TABLE competitor_ad ADD COLUMN app_name VARCHAR;
    ALTER TABLE competitor_ad ADD COLUMN platform VARCHAR;
    ALTER TABLE competitor_ad ADD COLUMN media_ref VARCHAR;
    ALTER TABLE competitor_ad ADD COLUMN is_active BOOLEAN;
    ALTER TABLE competitor_ad ADD COLUMN start_known BOOLEAN DEFAULT true;
    ALTER TABLE competitor_ad ADD COLUMN pulled_at TIMESTAMP DEFAULT now();
    CREATE TABLE competitor_observation (
        source VARCHAR, query_key VARCHAR, window_start DATE, window_end DATE,
        pulled_at TIMESTAMP DEFAULT now(), n_ads INTEGER,
        PRIMARY KEY (source, query_key, window_start, window_end)
    );
    CREATE TABLE competitor_longevity (
        source VARCHAR, ext_id VARCHAR, creative_id VARCHAR, start_date DATE, end_date DATE,
        entry_day INTEGER, duration_days INTEGER, event BOOLEAN, left_censored BOOLEAN,
        right_censored BOOLEAN, start_known BOOLEAN, window_start DATE, window_end DATE, rule_version VARCHAR,
        created_at TIMESTAMP DEFAULT now(), PRIMARY KEY (source, ext_id, rule_version)
    );
    """,
    # 8: động lực học và hệ gen (P6): chuỗi tuần theo cụm, vùng nóng, đường cong nhàm, nút hệ gen
    """
    CREATE TABLE dyn_cluster_week (
        model_run_id VARCHAR, space_id VARCHAR, cluster INTEGER, week DATE,
        spend DOUBLE, impressions BIGINT, installs DOUBLE, n_creatives INTEGER, n_labeled INTEGER,
        n_wins INTEGER, spend_share DOUBLE, win_rate DOUBLE, cx DOUBLE, cy DOUBLE, competitor_new INTEGER,
        PRIMARY KEY (model_run_id, cluster, week)
    );
    CREATE TABLE dyn_region (
        model_run_id VARCHAR, space_id VARCHAR, cluster INTEGER, as_of DATE,
        growth DOUBLE, growth_lo DOUBLE, growth_hi DOUBLE, win_growth DOUBLE, shift DOUBLE, drift DOUBLE,
        competitor_growth DOUBLE, score DOUBLE, rank INTEGER, status VARCHAR,
        PRIMARY KEY (model_run_id, cluster)
    );
    CREATE TABLE fatigue_fit (
        model_run_id VARCHAR, creative_id VARCHAR, as_of DATE, axis VARCHAR,
        model VARCHAR, params JSON, n_points INTEGER, peak DOUBLE, current_ratio DOUBLE,
        end_t DOUBLE, end_lo DOUBLE, end_hi DOUBLE, end_date DATE, status VARCHAR,
        PRIMARY KEY (model_run_id, creative_id)
    );
    CREATE TABLE genome_node (
        model_run_id VARCHAR, node VARCHAR, parent VARCHAR, depth INTEGER, n_labels INTEGER,
        shrink DOUBLE, coef JSON, cluster_prior JSON, PRIMARY KEY (model_run_id, node)
    );
    """,
    # 9: sinh thái creative (P13): mật độ, tham số mô hình, đơn vị, chẩn đoán, xâm nhập, phân nhánh, ngữ pháp
    """
    CREATE TABLE eco_density (
        model_run_id VARCHAR, geo VARCHAR, week DATE, creative_id VARCHAR,
        owner VARCHAR CHECK (owner IN ('own', 'competitor')), n_raw DOUBLE, n_norm DOUBLE, proxy VARCHAR,
        PRIMARY KEY (model_run_id, geo, week, creative_id)
    );
    CREATE TABLE eco_param (
        model_run_id VARCHAR, name VARCHAR, value DOUBLE, lo DOUBLE, hi DOUBLE, truth DOUBLE,
        PRIMARY KEY (model_run_id, name)
    );
    CREATE TABLE eco_unit (
        model_run_id VARCHAR, creative_id VARCHAR, geo VARCHAR, week DATE, y DOUBLE, fitted DOUBLE,
        r_hat DOUBLE, crowd_own DOUBLE, crowd_comp DOUBLE, freq_term DOUBLE, age_term DOUBLE, weight DOUBLE,
        PRIMARY KEY (model_run_id, creative_id, geo, week)
    );
    CREATE TABLE eco_creative (
        model_run_id VARCHAR, creative_id VARCHAR, as_of DATE, crowding DOUBLE, crowding_pct DOUBLE,
        death VARCHAR CHECK (death IN ('wearout', 'imitated', 'insufficient', 'alive')),
        decline DOUBLE, wear_part DOUBLE, comp_part DOUBLE, own_part DOUBLE, wear_share DOUBLE,
        share_lo DOUBLE, share_hi DOUBLE, comp_share DOUBLE, comp_lo DOUBLE, comp_hi DOUBLE,
        n_weeks INTEGER, reason VARCHAR,
        PRIMARY KEY (model_run_id, creative_id)
    );
    CREATE TABLE eco_invasion (
        model_run_id VARCHAR, cand_key VARCHAR, near_creative_id VARCHAR, geo VARCHAR, week DATE,
        x DOUBLE, y DOUBLE, fitness DOUBLE, lo DOUBLE, hi DOUBLE, baseline DOUBLE, rank INTEGER,
        PRIMARY KEY (model_run_id, cand_key, geo)
    );
    CREATE TABLE eco_branch (
        model_run_id VARCHAR, motif INTEGER, cx DOUBLE, cy DOUBLE, density DOUBLE, density_pct DOUBLE,
        grad_norm DOUBLE, curvature DOUBLE, branching BOOLEAN,
        PRIMARY KEY (model_run_id, motif)
    );
    CREATE TABLE eco_grammar (
        model_run_id VARCHAR, model VARCHAR CHECK (model IN ('order', 'bag')), metric VARCHAR,
        value DOUBLE, lo DOUBLE, hi DOUBLE, n INTEGER,
        PRIMARY KEY (model_run_id, model, metric)
    );
    CREATE TABLE eco_storyboard (
        model_run_id VARCHAR, idx INTEGER, base_creative_id VARCHAR, tokens JSON, ops JSON,
        grammar_score DOUBLE, fitness DOUBLE, lo DOUBLE, hi DOUBLE,
        PRIMARY KEY (model_run_id, idx)
    );
    CREATE TABLE eco_terrain (
        model_run_id VARCHAR, space_id VARCHAR, week DATE, gx INTEGER, gy INTEGER, x DOUBLE, y DOUBLE,
        crowding DOUBLE, fitness DOUBLE,
        PRIMARY KEY (model_run_id, week, gx, gy)
    );
    CREATE TABLE eco_identify (
        model_run_id VARCHAR, design VARCHAR CHECK (design IN ('fe', 'iv')), estimate DOUBLE, se DOUBLE,
        lo DOUBLE, hi DOUBLE, n INTEGER, diagnostics JSON,
        PRIMARY KEY (model_run_id, design)
    );
    """,
    # 10: nhân quả + đối chứng (P7): hiệu ứng DML, gợi ý cặp, cột cf_pair/experiment, kết quả, posterior
    """
    CREATE TABLE causal_effect (
        model_run_id VARCHAR, genre VARCHAR, axis VARCHAR, metric VARCHAR, estimator VARCHAR,
        theta DOUBLE, se DOUBLE, lo DOUBLE, hi DOUBLE, p_value DOUBLE, n INTEGER, n_clusters INTEGER,
        d_sd DOUBLE, rv DOUBLE, status VARCHAR, note VARCHAR,
        PRIMARY KEY (model_run_id, genre, axis)
    );
    CREATE TABLE causal_suggestion (
        model_run_id VARCHAR, genre VARCHAR, axis VARCHAR, base_id VARCHAR, direction INTEGER,
        delta DOUBLE, priority DOUBLE, rank INTEGER, reason VARCHAR,
        PRIMARY KEY (model_run_id, genre, axis, base_id)
    );
    ALTER TABLE cf_pair ADD COLUMN status VARCHAR;
    ALTER TABLE cf_pair ADD COLUMN editor VARCHAR;
    ALTER TABLE cf_pair ADD COLUMN editor_version VARCHAR;
    ALTER TABLE cf_pair ADD COLUMN concept VARCHAR;
    ALTER TABLE cf_pair ADD COLUMN mask JSON;
    ALTER TABLE cf_pair ADD COLUMN prompt VARCHAR;
    ALTER TABLE cf_pair ADD COLUMN achieved_delta DOUBLE;
    ALTER TABLE cf_pair ADD COLUMN leak_detail JSON;
    ALTER TABLE cf_pair ADD COLUMN created_at TIMESTAMP DEFAULT now();
    ALTER TABLE experiment ADD COLUMN genre VARCHAR;
    ALTER TABLE experiment ADD COLUMN metric VARCHAR;
    ALTER TABLE experiment ADD COLUMN delta DOUBLE;
    ALTER TABLE experiment ADD COLUMN prior JSON;
    ALTER TABLE experiment ADD COLUMN effect_run_id VARCHAR;
    ALTER TABLE experiment ADD COLUMN exported_at TIMESTAMP;
    ALTER TABLE experiment ADD COLUMN updated_at TIMESTAMP;
    CREATE TABLE experiment_result (
        experiment_id VARCHAR, arm VARCHAR, date DATE, impressions BIGINT, clicks BIGINT,
        installs DOUBLE, spend DOUBLE, source_sha VARCHAR, imported_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (experiment_id, arm, date)
    );
    CREATE TABLE causal_posterior (
        genre VARCHAR, axis VARCHAR, metric VARCHAR, mu DOUBLE, sd DOUBLE, prior_mu DOUBLE, prior_sd DOUBLE,
        n_exp INTEGER, sources JSON, updated_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (genre, axis, metric)
    );
    """,
    # 11: sinh vào vùng trống + bandit (P8): cột candidate, vùng trống, arm/quan sát/chia ngân sách bandit
    """
    ALTER TABLE candidate ADD COLUMN void_run_id VARCHAR;
    ALTER TABLE candidate ADD COLUMN void_key VARCHAR;
    ALTER TABLE candidate ADD COLUMN app_id VARCHAR;
    ALTER TABLE candidate ADD COLUMN geo VARCHAR;
    ALTER TABLE candidate ADD COLUMN near_creative_id VARCHAR;
    ALTER TABLE candidate ADD COLUMN x DOUBLE;
    ALTER TABLE candidate ADD COLUMN y DOUBLE;
    ALTER TABLE candidate ADD COLUMN fitness DOUBLE;
    ALTER TABLE candidate ADD COLUMN fitness_lo DOUBLE;
    ALTER TABLE candidate ADD COLUMN fitness_hi DOUBLE;
    ALTER TABLE candidate ADD COLUMN axis_delta JSON;
    ALTER TABLE candidate ADD COLUMN storyboard JSON;
    ALTER TABLE candidate ADD COLUMN brief_backend VARCHAR;
    ALTER TABLE candidate ADD COLUMN brief_version VARCHAR;
    ALTER TABLE candidate ADD COLUMN generator VARCHAR;
    ALTER TABLE candidate ADD COLUMN generator_version VARCHAR;
    ALTER TABLE candidate ADD COLUMN score_run_id VARCHAR;
    ALTER TABLE candidate ADD COLUMN score_source VARCHAR;
    ALTER TABLE candidate ADD COLUMN score_pct DOUBLE;
    ALTER TABLE candidate ADD COLUMN reason VARCHAR;
    ALTER TABLE candidate ADD COLUMN updated_at TIMESTAMP;
    CREATE TABLE gen_void (
        model_run_id VARCHAR, void_key VARCHAR, geo VARCHAR, week DATE, near_creative_id VARCHAR,
        z JSON, x DOUBLE, y DOUBLE, fitness DOUBLE, lo DOUBLE, hi DOUBLE, baseline DOUBLE,
        rank INTEGER, rank_baseline INTEGER, storyboard JSON,
        PRIMARY KEY (model_run_id, void_key, geo)
    );
    CREATE TABLE bandit_arm (
        bandit_id VARCHAR, arm_id VARCHAR, candidate_id VARCHAR, creative_id VARCHAR, metric VARCHAR,
        prior_a DOUBLE, prior_b DOUBLE, succ DOUBLE, trials DOUBLE, status VARCHAR,
        created_at TIMESTAMP DEFAULT now(), updated_at TIMESTAMP,
        PRIMARY KEY (bandit_id, arm_id)
    );
    CREATE TABLE bandit_obs (
        bandit_id VARCHAR, arm_id VARCHAR, date DATE, impressions BIGINT, clicks BIGINT, installs DOUBLE,
        spend DOUBLE, source_sha VARCHAR, imported_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (bandit_id, arm_id, date)
    );
    CREATE TABLE bandit_alloc (
        model_run_id VARCHAR, bandit_id VARCHAR, arm_id VARCHAR, p_best DOUBLE, share DOUBLE, budget DOUBLE,
        post_mean DOUBLE, post_lo DOUBLE, post_hi DOUBLE, rank INTEGER,
        PRIMARY KEY (model_run_id, arm_id)
    );
    """,
    # 12: ngân sách và geo (P11): đường cong đáp ứng, gợi ý phân bổ, dự báo geo mới, cột thiết kế thí nghiệm
    """
    CREATE TABLE response_curve (
        model_run_id VARCHAR, network VARCHAR, campaign_ext_id VARCHAR, geo VARCHAR,
        metric VARCHAR CHECK (metric IN ('install', 'revenue')), app_id VARCHAR,
        n_days INTEGER, top DOUBLE, k DOUBLE, alpha DOUBLE, decay DOUBLE,
        top_lo DOUBLE, top_hi DOUBLE, k_lo DOUBLE, k_hi DOUBLE, alpha_lo DOUBLE, alpha_hi DOUBLE,
        decay_lo DOUBLE, decay_hi DOUBLE,
        spend_min DOUBLE, spend_max DOUBLE, spend_now DOUBLE, y_now DOUBLE, marginal_now DOUBLE,
        draws JSON, pooled_from VARCHAR, status VARCHAR, note VARCHAR,
        PRIMARY KEY (model_run_id, network, campaign_ext_id, geo, metric)
    );
    CREATE TABLE budget_suggestion (
        model_run_id VARCHAR, curve_run_id VARCHAR, network VARCHAR, campaign_ext_id VARCHAR, app_id VARCHAR,
        objective VARCHAR, currency VARCHAR, budget_now DOUBLE, budget_suggested DOUBLE, change_pct DOUBLE,
        spend_now_usd DOUBLE, spend_suggested_usd DOUBLE, y_now DOUBLE, y_mean DOUBLE, y_lo DOUBLE,
        y_hi DOUBLE, marginal_cost DOUBLE, binding VARCHAR, reason VARCHAR, rank INTEGER,
        PRIMARY KEY (model_run_id, network, campaign_ext_id)
    );
    CREATE TABLE geo_forecast (
        model_run_id VARCHAR, app_id VARCHAR, geo VARCHAR, region VARCHAR, running BOOLEAN,
        cpi_mean DOUBLE, cpi_lo DOUBLE, cpi_hi DOUBLE, ecpm_mean DOUBLE, ecpm_lo DOUBLE, ecpm_hi DOUBLE,
        roas_mean DOUBLE, roas_lo DOUBLE, roas_hi DOUBLE, n_obs INTEGER, source VARCHAR,
        competitor_ads INTEGER, score DOUBLE, rank INTEGER,
        PRIMARY KEY (model_run_id, app_id, geo)
    );
    ALTER TABLE experiment ADD COLUMN app_id VARCHAR;
    ALTER TABLE experiment ADD COLUMN design JSON;
    """,
    # 13: bảng quyết định tuần, sổ quyết định, cảnh báo (P12): cảnh báo chống lặp, gợi ý, quyết định,
    # follow-up, hiệu chỉnh độ tin cậy theo loại gợi ý
    """
    CREATE TABLE alert (
        alert_key VARCHAR PRIMARY KEY, kind VARCHAR, subject VARCHAR,
        app_id VARCHAR, network VARCHAR, geo VARCHAR, day DATE,
        severity VARCHAR CHECK (severity IN ('low', 'medium', 'high', 'critical')),
        value DOUBLE, baseline DOUBLE, threshold DOUBLE, n DOUBLE, message VARCHAR, playbook VARCHAR,
        status VARCHAR CHECK (status IN ('open', 'resolved', 'muted')),
        first_seen TIMESTAMP DEFAULT now(), last_seen TIMESTAMP DEFAULT now(),
        seen_count INTEGER DEFAULT 1, resolved_at TIMESTAMP
    );
    CREATE TABLE recommendation (
        id VARCHAR PRIMARY KEY, week DATE, app_id VARCHAR, kind VARCHAR, target VARCHAR, action VARCHAR,
        rationale VARCHAR, confidence DOUBLE, confidence_raw DOUBLE, expected_impact JSON,
        priority DOUBLE, rank INTEGER,
        evidence VARCHAR CHECK (evidence IN ('correlational', 'experimental')),
        source VARCHAR, source_run_id VARCHAR, metric VARCHAR, scope JSON,
        status VARCHAR DEFAULT 'open', created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE decision (
        id VARCHAR PRIMARY KEY, recommendation_id VARCHAR,
        verdict_user VARCHAR CHECK (verdict_user IN ('accept', 'reject', 'modify')),
        action VARCHAR, note VARCHAR, taken_at DATE, actor VARCHAR, created_at TIMESTAMP DEFAULT now()
    );
    CREATE TABLE decision_followup (
        decision_id VARCHAR, horizon_days INTEGER, due DATE,
        status VARCHAR CHECK (status IN ('pending', 'done', 'no_data')),
        metric VARCHAR, before DOUBLE, after DOUBLE, control_before DOUBLE, control_after DOUBLE,
        effect DOUBLE, lo DOUBLE, hi DOUBLE, n_before DOUBLE, n_after DOUBLE, method VARCHAR,
        verdict VARCHAR CHECK (verdict IN ('better', 'worse', 'inconclusive')), note VARCHAR,
        evaluated_at TIMESTAMP,
        PRIMARY KEY (decision_id, horizon_days)
    );
    CREATE TABLE calibration (
        kind VARCHAR, evidence VARCHAR, bins JSON, n INTEGER, hit_rate DOUBLE, brier DOUBLE,
        slope DOUBLE, intercept DOUBLE, updated_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (kind, evidence)
    );
    """,
    # 14: nhập app → quy trình một nút (P14): listing store của app, ảnh store, hồ sơ app, tập đối thủ,
    # tiến độ pipeline theo bước, gói kết quả
    """
    ALTER TABLE app ADD COLUMN bundle_id VARCHAR;
    ALTER TABLE app ADD COLUMN store_url VARCHAR;
    ALTER TABLE app ADD COLUMN developer VARCHAR;
    ALTER TABLE app ADD COLUMN description VARCHAR;
    ALTER TABLE app ADD COLUMN store_genres JSON;
    ALTER TABLE app ADD COLUMN rating DOUBLE;
    ALTER TABLE app ADD COLUMN rating_count BIGINT;
    ALTER TABLE app ADD COLUMN languages JSON;
    ALTER TABLE app ADD COLUMN countries JSON;
    ALTER TABLE app ADD COLUMN intake_source VARCHAR;
    ALTER TABLE app ADD COLUMN owned BOOLEAN;
    ALTER TABLE app ADD COLUMN intake_raw JSON;
    ALTER TABLE app ADD COLUMN updated_at TIMESTAMP;
    CREATE TABLE app_media (
        app_id VARCHAR, kind VARCHAR, ord INTEGER, sha VARCHAR, src_url VARCHAR,
        PRIMARY KEY (app_id, kind, ord)
    );
    CREATE TABLE app_profile (
        app_id VARCHAR, version INTEGER, genre_path VARCHAR, fields JSON, confidence JSON,
        backend VARCHAR, model VARCHAR, status VARCHAR, edited JSON, usd DOUBLE, input_hash VARCHAR,
        created_at TIMESTAMP DEFAULT now(), confirmed_at TIMESTAMP,
        PRIMARY KEY (app_id, version)
    );
    CREATE TABLE competitor_set (
        app_id VARCHAR, cand_key VARCHAR, name VARCHAR, store_id VARCHAR, platform VARCHAR,
        advertiser VARCHAR, sources VARCHAR[], score DOUBLE, score_parts JSON, n_ads INTEGER,
        selected BOOLEAN,
        updated_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (app_id, cand_key)
    );
    CREATE TABLE pipeline_run (
        run_id VARCHAR, app_id VARCHAR, step VARCHAR, step_no INTEGER,
        status VARCHAR CHECK (status IN ('pending', 'running', 'done', 'cached', 'skipped', 'failed',
                                         'blocked')),
        input_hash VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, usd DOUBLE, output JSON,
        reason VARCHAR,
        PRIMARY KEY (run_id, step)
    );
    CREATE TABLE app_pack (
        app_id VARCHAR, run_id VARCHAR, path VARCHAR, created_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (app_id, run_id)
    );
    """,
    # 15: domain plugin (P9): dấu domain của kho (kho tách theo domain), số liệu thí nghiệm store listing
    # (domain `store_listing`; kho ua_app để trống bảng này)
    """
    CREATE TABLE store_meta (key VARCHAR PRIMARY KEY, value VARCHAR);
    CREATE TABLE listing_metric (
        date DATE, store VARCHAR, app_id VARCHAR, experiment_id VARCHAR, variant VARCHAR, locale VARCHAR,
        creative_id VARCHAR, visitors DOUBLE, installs DOUBLE, extra JSON,
        created_at TIMESTAMP DEFAULT now(),
        PRIMARY KEY (date, store, app_id, experiment_id, variant, locale)
    );
    """,
]


def connect(path: Path | str) -> duckdb.DuckDBPyConnection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    migrate(con)
    return con


def current_version(con: duckdb.DuckDBPyConnection) -> int:
    con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER)")
    row = con.execute("SELECT max(version) FROM schema_version").fetchone()
    return row[0] or 0


def migrate(con: duckdb.DuckDBPyConnection) -> int:
    v = current_version(con)
    for i, sql in enumerate(MIGRATIONS[v:], start=v + 1):
        con.execute("BEGIN")
        try:
            con.execute(sql)
            con.execute("INSERT INTO schema_version VALUES (?)", [i])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return len(MIGRATIONS)
