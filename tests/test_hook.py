import pytest

from morphospace.perceive import hook


def test_window_rules():
    assert hook.hook_window([(0, 2.0)], 2.0, 3.0) == (0.0, 2.0)  # video 2 s ⇒ [0, 2]
    assert hook.hook_window([(0, 4.0), (4.0, 9.0)], 9.0, 3.0) == (0.0, 4.0)  # shot đầu 4 s
    assert hook.hook_window([(0, 1.0), (1.0, 9.0)], 9.0, 3.0) == (0.0, 3.0)
    assert hook.hook_window([(0, 0)], 0.0, 3.0) == (0.0, 0.0)  # ảnh


def _f(feats):
    return {f.name: f for f in feats}


def test_pace_features():
    shots = [(0, 1.0), (1.0, 2.0), (2.0, 5.0)]
    f = _f(hook.hook_features(shots, 5.0, [], [], 3.0))
    assert f["pace.n_shots"].value == 3
    assert f["pace.first_cut_s"].value == 1.0
    assert f["pace.mean_shot_s"].value == pytest.approx(5 / 3)
    assert f["pace.shots_per_10s"].value == pytest.approx(6.0)
    assert f["hook.window_s"].value == 3.0


def test_single_shot_first_cut_is_none():
    f = _f(hook.hook_features([(0, 4.0)], 4.0, [], [], 3.0))
    assert f["pace.first_cut_s"].value is None
    assert f["pace.n_shots"].value == 1


def test_text_and_speech_features():
    ocr = [
        {"t_s": 0.5, "text": "SALE 50%", "confidence": 0.9, "box": [0, 0, 0.5, 0.2]},
        {"t_s": 5.0, "text": "Tải ngay", "confidence": 0.9, "box": [0, 0.8, 1, 1]},
    ]
    asr = [{"start_s": 0.2, "end_s": 1.0, "text": "xin chào", "lang": "vi", "confidence": 0.8}]
    f = _f(hook.hook_features([(0, 2.0), (2.0, 6.0)], 6.0, ocr, asr, 3.0))
    assert f["hook.first_text"].value_json == "SALE 50%"
    assert f["hook.first_speech"].value_json == "xin chào"
    assert f["hook.text_area_pct"].value == pytest.approx(0.1)
    assert f["text.area_pct"].value == pytest.approx((0.1 + 0.2) / 2)
    assert f["text.n_words"].value == 4
