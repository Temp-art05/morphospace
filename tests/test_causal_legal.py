"""Pháp lý P7 (EU AI Act Đ5(1)(g)): prompt sửa ảnh không nhắc chủng tộc/màu da/dân tộc."""

from morphospace.causal import edit_specs

BANNED = ("skin", "race", "racial", "ethnic", "ethnicity", "complexion", "màu da", "chủng tộc", "dân tộc")


def test_prompts_have_no_sensitive_attributes():
    for spec in edit_specs.EDIT_SPECS.values():
        texts = [
            spec.prompt_template,
            spec.prompt(0.3),
            spec.prompt(-0.3),
            *spec.concepts,
            *spec.related_tags,
        ]
        for t in texts:
            low = t.lower()
            assert not [b for b in BANNED if b in low], (spec.axis, t)


def test_people_prompt_keeps_identity():
    p = edit_specs.EDIT_SPECS["people"].prompt(0.3).lower()
    assert "identity unchanged" in p
