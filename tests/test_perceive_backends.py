"""Backend thật của perceive, kiểm KHÔNG cần thư viện nặng: Protocol, import lười, licence, key, ổ, parse."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from morphospace import disk
from morphospace.models import registry
from morphospace.perceive import base, tag_schema
from morphospace.perceive.backends import _common

B = "morphospace.perceive.backends."

# (module, lớp, Protocol, thư viện chặn để giả lập thiếu, extra mong đợi)
ENGINES = [
    ("transnet", "TransNetShots", base.ShotDetector, ["transnetv2_pytorch", "transnetv2"], "perceive"),
    ("scenedetect_", "SceneDetectShots", base.ShotDetector, ["scenedetect"], "perceive"),
    ("paddle_ocr", "PaddleOcr", base.OcrEngine, ["paddleocr"], "ocr"),
    ("whisper_mlx", "WhisperMlx", base.AsrEngine, ["mlx_whisper"], "mlx"),
    ("siglip2", "Siglip2Encoder", base.ImageEncoder, ["torch", "transformers"], "perceive"),
    ("dinov3", "Dinov3Encoder", base.ImageEncoder, ["torch", "transformers"], "perceive"),
    ("qwen_vl_emb", "QwenVlEmbEncoder", base.ImageEncoder, ["torch", "transformers"], "perceive"),
    ("clap", "ClapEncoder", base.AudioEncoder, ["torch", "transformers"], "perceive"),
    ("sam3_mlx", "Sam3Segmenter", base.Segmenter, ["mlx_vlm"], "mlx"),
    ("qwen_tagger_mlx", "QwenTaggerMlx", base.TagClient, ["mlx_vlm"], "mlx"),
    ("api_tagger", "GeminiTagClient", base.TagClient, ["google.genai"], "cloud"),
    ("api_tagger", "ClaudeTagClient", base.TagClient, ["anthropic"], "cloud"),
]
BLOCKED = [
    ("qalign", "QAlignScorer", base.QualityScorer),
    ("brand_attention", "BrandAttention", base.SaliencyModel),
]
DIMS = {"Siglip2Encoder": 1152, "Dinov3Encoder": 1024, "QwenVlEmbEncoder": 2048, "ClapEncoder": 512}
API_KEYS = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY")
FAKE_SECRET = "sk-FAKE-do-not-print-0123456789"


def make(mod: str, cls: str, cfg, **opts):
    return getattr(importlib.import_module(B + mod), cls)(cfg, **opts)


@pytest.fixture
def cfg(ms_root, monkeypatch):
    for k in API_KEYS:
        monkeypatch.delenv(k, raising=False)
    return ms_root


@pytest.mark.parametrize(("mod", "cls", "proto"), [e[:3] for e in ENGINES] + BLOCKED)
def test_engine_satisfies_protocol(cfg, mod, cls, proto):
    e = make(mod, cls, cfg)
    assert isinstance(e, proto)
    assert isinstance(e, base.Engine)
    assert e.model == e.key
    assert e.model_version == registry.REGISTRY[e.key].version and e.model_version
    assert e.calls == 0
    if cls in DIMS:
        assert e.dim == DIMS[cls]


@pytest.mark.parametrize(("mod", "cls", "proto", "libs", "extra"), ENGINES)
def test_missing_library_is_unavailable_with_hint(cfg, monkeypatch, mod, cls, proto, libs, extra):
    for k in API_KEYS:
        monkeypatch.setenv(k, FAKE_SECRET)
    for lib in libs:
        monkeypatch.setitem(sys.modules, lib, None)
    e = make(mod, cls, cfg)
    with pytest.raises(base.BackendUnavailable) as ei:
        e.load()
    msg = str(ei.value)
    assert f"uv sync --extra {extra}" in msg
    assert ei.value.extra == extra
    assert FAKE_SECRET not in msg
    assert e.calls == 0


@pytest.mark.parametrize(("mod", "cls", "proto"), BLOCKED)
def test_unverified_licence_backends_are_unavailable(cfg, monkeypatch, mod, cls, proto):
    calls = []
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: calls.append("disk"))
    e = make(mod, cls, cfg)
    with pytest.raises(base.BackendUnavailable, match="licence"):
        e.load()
    assert calls == []  # chặn trước khi chạm ổ/weights


@pytest.mark.parametrize(
    ("cls", "missing", "other"),
    [("GeminiTagClient", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"),
     ("ClaudeTagClient", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")],
)  # fmt: skip
def test_api_tagger_missing_key(cfg, monkeypatch, cls, missing, other):
    monkeypatch.setenv(other, FAKE_SECRET)
    e = make("api_tagger", cls, cfg)
    with pytest.raises(base.BackendUnavailable) as ei:
        e.load()
    msg = str(ei.value)
    assert f"thiếu {missing} trong .env" in msg
    assert FAKE_SECRET not in msg


def test_api_tagger_empty_key_counts_as_missing(cfg, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    with pytest.raises(base.BackendUnavailable, match="GEMINI_API_KEY"):
        make("api_tagger", "GeminiTagClient", cfg).load()


def _item(kind="image", dur=0.0):
    info = base.MediaInfo(kind, 540, 960, dur, 30.0 if dur else 0.0, kind == "video")
    return base.Item("c1", kind, Path("/nonexistent.mp4"), info)


@pytest.mark.parametrize("cls", ["GeminiTagClient", "ClaudeTagClient"])
@pytest.mark.parametrize("seg", ["full", "hook"])
def test_api_estimate_positive(cfg, cls, seg):
    e = make("api_tagger", cls, cfg)
    assert e.provider in ("gemini", "claude")
    for it in (_item(), _item("video", 30.0)):
        usd = e.estimate_usd(it, seg)
        assert 0 < usd < 1.0


def test_gemini_estimate_grows_with_duration(cfg):
    e = make("api_tagger", "GeminiTagClient", cfg)
    assert e.estimate_usd(_item("video", 60.0), "full") > e.estimate_usd(_item("video", 10.0), "full")


def test_local_tagger_is_free(cfg):
    e = make("qwen_tagger_mlx", "QwenTaggerMlx", cfg)
    assert e.provider == "local"
    assert e.estimate_usd(_item(), "full") == 0
    assert e.estimate_usd(_item("video", 30.0), "hook") == 0


# --- canh ổ trước khi tải weights -------------------------------------------------------------------------


def _fake_torch():
    t = types.ModuleType("torch")
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    return t


def _fake_transformers(log, cached: bool = False):
    tf = types.ModuleType("transformers")

    class _M:
        def to(self, *_):
            return self

        def eval(self):
            return self

    class _Auto:
        @staticmethod
        def from_pretrained(*a, **k):
            if k.get("local_files_only") and not cached:
                raise OSError("chưa có trong cache")
            log.append(("weights", k.get("cache_dir")))
            return _M()

    for n in ("AutoModel", "AutoProcessor", "AutoImageProcessor", "ClapModel", "ClapProcessor"):
        setattr(tf, n, _Auto)
    return tf


def _fake_hub(log, cached: bool = False):
    hub = types.ModuleType("huggingface_hub")

    def snapshot_download(repo_id, cache_dir=None, **k):
        if k.get("local_files_only") and not cached:
            raise FileNotFoundError("chưa có trong cache")
        log.append(("weights", cache_dir))
        return str(cache_dir)

    hub.snapshot_download = snapshot_download
    return hub


@pytest.mark.parametrize(
    ("mod", "cls"),
    [("siglip2", "Siglip2Encoder"), ("dinov3", "Dinov3Encoder"), ("qwen_vl_emb", "QwenVlEmbEncoder"),
     ("clap", "ClapEncoder"), ("whisper_mlx", "WhisperMlx")],
)  # fmt: skip
def test_ensure_free_called_before_weights(cfg, monkeypatch, mod, cls):
    log: list = []
    monkeypatch.setattr(
        disk, "ensure_free", lambda path, min_gb, need_bytes=0: log.append(("disk", Path(path), need_bytes))
    )
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(log))
    monkeypatch.setitem(sys.modules, "huggingface_hub", _fake_hub(log))
    monkeypatch.setitem(sys.modules, "mlx_whisper", types.ModuleType("mlx_whisper"))
    e = make(mod, cls, cfg)
    e.load()
    assert log[0][0] == "disk"
    spec = registry.REGISTRY[e.key]
    assert log[0][1] == cfg.models_cache
    assert log[0][2] == int(spec.size_gb * 1e9)
    weights = [x for x in log if x[0] == "weights"]
    assert weights and all(str(cfg.models_cache) in str(w[1]) for w in weights)
    e.unload()


@pytest.mark.parametrize(("mod", "cls"), [("siglip2", "Siglip2Encoder"), ("clap", "ClapEncoder")])
def test_cached_hf_weights_skip_disk_check(cfg, monkeypatch, mod, cls):
    """Weights đã có trong cache ⇒ không canh ổ (ổ gần ngưỡng không bị chặn vô cớ)."""
    log: list = []

    def full(*a, **k):
        raise disk.DiskFullError("đầy")

    monkeypatch.setattr(disk, "ensure_free", full)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(log, cached=True))
    e = make(mod, cls, cfg)
    e.load()
    assert [x[0] for x in log] == ["weights", "weights"]
    e.unload()


def test_disk_full_stops_before_weights(cfg, monkeypatch):
    log: list = []

    def full(*a, **k):
        raise disk.DiskFullError("đầy")

    monkeypatch.setattr(disk, "ensure_free", full)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(log))
    with pytest.raises(disk.DiskFullError):
        make("siglip2", "Siglip2Encoder", cfg).load()
    assert log == []


# --- tagger local: parse + thử lại 1 lần ------------------------------------------------------------------


def _valid_payload(segment="full"):
    out = {}
    for f in tag_schema.inferred_fields(segment):
        v = [f.values[0]] if f.kind == "list_enum" else (True if f.kind == "bool" else f.values[0])
        out[f.name] = {"value": v, "confidence": 0.8}
    return out


def _tagger_with_replies(cfg, replies):
    e = make("qwen_tagger_mlx", "QwenTaggerMlx", cfg)
    seq = list(replies)
    prompts = []

    def gen(text, frames):
        prompts.append(text)
        return seq.pop(0)

    e._generate = gen
    return e, prompts


def test_local_tagger_retries_once_then_succeeds(cfg):
    good = "```json\n" + json.dumps(_valid_payload()) + "\n```"
    e, prompts = _tagger_with_replies(cfg, ["không phải json", good])
    frames = np.zeros((6, 8, 8, 3), dtype=np.uint8)
    out = e.tag(_item(), "full", frames, tag_schema.json_schema("full"), {"ocr": "SALE"})
    assert tag_schema.validate(out, source="inferred", segment="full")
    assert e.calls == 2
    assert "invalid" in prompts[1]


def test_local_tagger_rejects_schema_violation_twice(cfg):
    bad = _valid_payload()
    bad["skin_tone"] = {"value": "x", "confidence": 0.5}
    e, _ = _tagger_with_replies(cfg, [json.dumps(bad), json.dumps({"people_count": {"value": "9"}})])
    with pytest.raises(ValueError, match="sau 2 lần"):
        e.tag(_item(), "full", np.zeros((1, 8, 8, 3), np.uint8), tag_schema.json_schema("full"), {})
    assert e.calls == 2


def test_local_tagger_hook_segment(cfg):
    e, prompts = _tagger_with_replies(cfg, [json.dumps(_valid_payload("hook"))])
    frames = np.zeros((2, 8, 8, 3), np.uint8)
    out = e.tag(_item("video", 9.0), "hook", frames, tag_schema.json_schema("hook"), {})
    assert "hook_type" in out and e.calls == 1
    assert "HOOK" in prompts[0]


# --- Claude/Gemini với client giả (không mạng) ------------------------------------------------------------


def test_claude_tag_with_fake_client(cfg):
    e = make("api_tagger", "ClaudeTagClient", cfg)
    sent = {}

    class Msgs:
        def create(self, **kw):
            sent.update(kw)
            block = types.SimpleNamespace(type="text", text=json.dumps(_valid_payload()))
            return types.SimpleNamespace(stop_reason="end_turn", content=[block])

    e._model = types.SimpleNamespace(messages=Msgs())
    e._model_id = registry.REGISTRY["claude-sonnet"].hf_id
    out = e.tag(_item(), "full", np.zeros((12, 8, 8, 3), np.uint8), tag_schema.json_schema("full"), {})
    assert tag_schema.validate(out, source="inferred", segment="full")
    assert e.calls == 1
    assert sent["model"] == "claude-sonnet-5-5"
    imgs = [c for c in sent["messages"][0]["content"] if c["type"] == "image"]
    assert len(imgs) == 8  # MAX_FRAMES
    schema_sent = json.dumps(sent["output_config"]["format"]["schema"])
    assert "minimum" not in schema_sent and "maximum" not in schema_sent


def test_claude_schema_keeps_field_names():
    from morphospace.perceive.backends.api_tagger import claude_schema

    s = {"type": "object", "properties": {"title": {"type": "number", "minimum": 0}}, "title": "x"}
    assert claude_schema(s) == {"type": "object", "properties": {"title": {"type": "number"}}}


def test_gemini_tag_with_fake_client(cfg):
    e = make("api_tagger", "GeminiTagClient", cfg)
    sent = {}

    class Part:
        @staticmethod
        def from_bytes(data, mime_type):
            return ("bytes", mime_type)

        @staticmethod
        def from_text(text):
            return ("text", text)

    e._types = types.SimpleNamespace(Part=Part, GenerateContentConfig=lambda **kw: kw)

    class Models:
        def generate_content(self, model, contents, config):
            sent.update(model=model, contents=contents, config=config)
            return types.SimpleNamespace(text=json.dumps(_valid_payload()))

    e._model = types.SimpleNamespace(models=Models())
    e._model_id = registry.REGISTRY["gemini-flash"].hf_id
    out = e.tag(_item(), "full", np.zeros((3, 8, 8, 3), np.uint8), tag_schema.json_schema("full"), {})
    assert "people_count" in out and e.calls == 1
    assert sent["config"]["response_mime_type"] == "application/json"
    assert sum(1 for c in sent["contents"] if c == ("bytes", "image/png")) == 3


# --- tiện ích parse ---------------------------------------------------------------------------------------


def test_shots_from_cuts_cover_duration():
    s = _common.shots_from_cuts([2.0, 0.0, 1.0, 1.0, 9.0], 3.0)
    assert s == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert _common.shots_from_cuts([], 2.5) == [(0.0, 2.5)]


def test_paddle_result_normalised_boxes():
    from morphospace.perceive.backends.paddle_ocr import parse_result

    boxes = np.array([[10, 20, 50, 40], [0, 0, 1, 1]])
    res = {"rec_texts": ["SALE", " "], "rec_scores": [0.93, 0.5], "rec_boxes": boxes}
    out = parse_result(res, 100, 200)
    assert out == [{"text": "SALE", "confidence": pytest.approx(0.93), "box": [0.1, 0.1, 0.5, 0.2]}]
    poly = {"rec_texts": ["X"], "rec_scores": [0.5], "rec_boxes": [],
            "rec_polys": [np.array([[0, 0], [200, 0], [200, 10], [0, 10]])]}  # fmt: skip
    assert parse_result(poly, 100, 100)[0]["box"] == [0.0, 0.0, 1.0, 0.1]


def test_whisper_result_parse():
    from morphospace.perceive.backends.whisper_mlx import parse_result

    r = {"language": "vi", "segments": [
        {"start": 0.0, "end": 1.2, "text": " xin chào ", "avg_logprob": -0.1,
         "words": [{"word": " xin", "start": 0.0, "end": 0.5, "probability": 0.9}]},
        {"start": 1.2, "end": 2.0, "text": "  "},
    ]}  # fmt: skip
    out = parse_result(r)
    assert len(out) == 1
    assert out[0]["text"] == "xin chào" and out[0]["lang"] == "vi"
    assert 0 < out[0]["confidence"] <= 1
    assert out[0]["words"][0]["word"] == "xin"


def test_l2norm_and_resample():
    v = _common.l2norm(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert v.dtype == np.float32 and np.allclose(v[0], [0.6, 0.8]) and np.allclose(v[1], 0)
    a = _common.resample(np.ones(16000, np.float32), 16000, 48000)
    assert len(a) == 48000 and a.dtype == np.float32


def test_parse_json_object_errors():
    with pytest.raises(ValueError):
        _common.parse_json_object("không có")
    assert _common.parse_json_object('trả lời: {"a": 1} xong') == {"a": 1}


def test_cached_whisper_skips_disk_check(cfg, monkeypatch):
    log: list = []
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: log.append(("disk",)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", _fake_hub(log, cached=True))
    monkeypatch.setitem(sys.modules, "mlx_whisper", types.ModuleType("mlx_whisper"))
    e = make("whisper_mlx", "WhisperMlx", cfg)
    e.load()
    assert ("disk",) not in log and log[0][0] == "weights"


def test_offline_never_downloads_weights(cfg, monkeypatch):
    """Serve (`offline=True`): thiếu weights ⇒ BackendUnavailable + hint pull; không canh ổ, không tải."""
    log: list = []
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: log.append(("disk",)))
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers(log))
    from morphospace.space import search

    enc = search.text_encoder_for(cfg, "semantic", "siglip2", 1152)
    with pytest.raises(base.BackendUnavailable, match="ms models pull siglip2"):
        enc.load()
    assert log == []


def test_feature_tensor_handles_transformers_4_and_5():
    """transformers 4 trả tensor, 5 trả BaseModelOutputWithPooling (vector ở pooler_output)."""
    from morphospace.perceive.backends._common import feature_tensor

    class T:  # giả tensor: có .float()
        def float(self):
            return self

    t = T()
    assert feature_tensor(t) is t
    assert feature_tensor(types.SimpleNamespace(pooler_output=t, last_hidden_state=None)) is t
    with pytest.raises(TypeError):
        feature_tensor(types.SimpleNamespace(last_hidden_state=None))
