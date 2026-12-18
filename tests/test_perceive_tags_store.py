from morphospace.perceive import pipeline


def _tags(con):
    return con.execute(
        "SELECT creative_id, field, value, segment, source, model, model_version FROM tag"
    ).fetchall()


def test_tags_have_provenance_and_force_no_duplicate(perceive_ran):
    cfg, con, ids, _ = perceive_ran
    only = ["tagger"]
    first = _tags(con)
    assert first and all(r[4] == "inferred" and r[5] == "fake-tagger" and r[6] == "fake-1" for r in first)
    pipeline.run_pipeline(con, cfg, stages=pipeline.build_stages("fake", cfg.perceive), only=only, force=True)
    assert sorted(_tags(con)) == sorted(first)


def test_dropped_field_not_written(perceive_env):
    cfg, con, ids = perceive_env
    con.execute(
        "INSERT INTO tag_field_status (field, segment, status, kappa) "
        "VALUES ('narrative', 'full', 'dropped', 0.2)"
    )
    pipeline.run_pipeline(con, cfg, stages=pipeline.build_stages("fake", cfg.perceive),
                          only=["shots", "hook", "tagger"])  # fmt: skip
    fields = {r[1] for r in _tags(con)}
    assert "narrative" not in fields and "polish" in fields
    raw = con.execute(
        "SELECT output FROM perceive_run WHERE stage='tagger' AND status='done' LIMIT 1"
    ).fetchone()[0]
    assert "narrative" in raw
