"""Backend sửa ảnh thật (P7) kiểm KHÔNG cần thư viện nặng / mạng / key thật: licence, import lười, key,
budget trước request, không lộ key."""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import logging
import subprocess
import sys
import types

import httpx
import numpy as np
import pytest
from PIL import Image

from morphospace import budget, disk
from morphospace.causal.edit_specs import EDIT_SPECS
from morphospace.causal.editors import Editor, get_editor
from morphospace.models import registry
from morphospace.perceive.base import BackendUnavailable

FAKE_KEY = "test-key-123"
KEYS = ("DASHSCOPE_API_KEY", "GEMINI_API_KEY")
SPEC = EDIT_SPECS["color"]


@pytest.fixture
def cfg(ms_root, monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    return ms_root


def _img(h: int = 24, w: int = 40) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _mask(img: np.ndarray) -> np.ndarray:
    m = np.zeros(img.shape[:2], dtype=bool)
    m[: img.shape[0] // 2] = True
    return m


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _cost_rows(con) -> int:
    return con.execute("SELECT count(*) FROM api_cost").fetchone()[0]


# --- registry + licence ---------------------------------------------------------------------------------


def test_klein_9b_blocked_by_licence(cfg):
    with pytest.raises(registry.LicenceError, match="FLUX-NC"):
        get_editor("flux2-klein-9b", cfg)


def test_for_stage_edit_lists_allowed_and_blocked():
    specs = {s.key: s for s in registry.for_stage("edit")}
    assert specs["flux2-klein-9b"].commercial_ok is False
    for k in ("flux2-klein-4b", "qwen-image-edit", "gemini-image"):
        assert specs[k].commercial_ok, k
        assert specs[k].version, k
    assert specs["flux2-klein-4b"].extra == "edit" and specs["flux2-klein-4b"].backend == "torch"
    assert specs["gemini-image"].extra == "cloud" and specs["gemini-image"].local is False
    assert specs["qwen-image-edit"].local is False


def test_editor_modules_import_without_heavy_libs():
    code = (
        "import sys\n"
        "import morphospace.causal.editors.flux_klein, morphospace.causal.editors.qwen_api\n"
        "import morphospace.causal.editors.gemini_image\n"
        "bad = [k for k in ('torch', 'diffusers', 'transformers', 'google.genai') if k in sys.modules]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("key", ["flux2-klein-4b", "qwen-image-edit", "gemini-image"])
def test_real_editors_satisfy_protocol(cfg, con, key):
    e = get_editor(key, cfg, con)
    assert isinstance(e, Editor)
    assert e.key == key and e.model == key
    assert e.model_version == registry.REGISTRY[key].version
    assert e.calls == 0


# --- FLUX.2 klein 4B (local) ----------------------------------------------------------------------------


def test_flux_missing_extra_unavailable_no_download(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "diffusers", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    hits = []
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: hits.append(a))
    e = get_editor("flux2-klein-4b", cfg)
    with pytest.raises(BackendUnavailable) as ei:
        e.load()
    assert ei.value.extra == "edit"
    assert hits == []  # chưa tới bước có thể tải


def _fake_torch() -> types.ModuleType:
    t = types.ModuleType("torch")

    class Gen:
        def __init__(self, device="cpu"):
            self.device = device
            self.seed = None

        def manual_seed(self, s):
            self.seed = s
            return self

    t.Generator = Gen
    t.bfloat16 = "bf16"
    t.float32 = "f32"
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True))
    t.mps = types.SimpleNamespace(empty_cache=lambda: None)

    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    t.inference_mode = lambda: _Ctx()
    return t


def _fake_diffusers(log: list, cls_name: str = "Flux2KleinPipeline") -> types.ModuleType:
    d = types.ModuleType("diffusers")

    class Pipe:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            log.append(("from_pretrained", repo, kw.get("cache_dir")))
            return cls()

        def enable_model_cpu_offload(self, **kw):
            log.append(("offload",))

        def __call__(self, **kw):
            log.append(("call", kw["prompt"], kw["height"], kw["width"], kw["generator"].seed))
            img = kw["image"]
            assert max(img.size) <= 1024
            return types.SimpleNamespace(images=[Image.new("RGB", (kw["width"], kw["height"]), (9, 9, 9))])

    setattr(d, cls_name, Pipe)
    return d


def test_flux_load_checks_disk_before_from_pretrained_and_edits(cfg, monkeypatch):
    log: list = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "diffusers", _fake_diffusers(log))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: log.append(("disk", k.get("need_bytes"))))
    e = get_editor("flux2-klein-4b", cfg)
    e.load()
    assert log[0][0] == "disk" and log[0][1] >= 8 * 1024**3
    assert log[1][0] == "from_pretrained" and log[1][1] == "black-forest-labs/FLUX.2-klein-4B"
    assert str(cfg.models_cache) in str(log[1][2])
    assert ("offload",) in log
    img = _img(1200, 1500)
    out = e.edit(img, _mask(img), SPEC, 0.3, seed=7)
    assert out.shape == img.shape and out.dtype == np.uint8
    call = next(x for x in log if x[0] == "call")
    assert call[1] == SPEC.prompt(0.3) and call[4] == 7
    assert call[2] % 16 == 0 and call[3] % 16 == 0 and max(call[2], call[3]) <= 1024
    assert e.calls == 1 and e.estimate_usd(img) == 0
    e.unload()
    assert e._model is None


def test_flux_pipeline_class_missing_unavailable(cfg, monkeypatch):
    log: list = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.setitem(sys.modules, "diffusers", _fake_diffusers(log, cls_name="SomethingElse"))
    monkeypatch.setattr(disk, "ensure_free", lambda *a, **k: log.append("disk"))
    with pytest.raises(BackendUnavailable, match="diffusers") as ei:
        get_editor("flux2-klein-4b", cfg).load()
    assert ei.value.extra == "edit" and log == []


# --- Qwen-Image-Edit qua DashScope (HTTP giả) -----------------------------------------------------------


def _dashscope_ok(result_png: bytes, seen: dict, con=None):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.setdefault("n", 0)
        seen["n"] += 1
        if request.method == "POST":
            if con is not None:
                seen["cost_rows_at_post"] = _cost_rows(con)
            seen["auth"] = request.headers.get("authorization")
            seen["url"] = str(request.url)
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "output": {"choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": [{"image": "https://dashscope-result.test/out.png"}]}}]},
                "request_id": "req-1",
            })  # fmt: skip
        assert request.method == "GET" and request.url.host == "dashscope-result.test"
        return httpx.Response(200, content=result_png)

    return handler


def test_qwen_happy_path_charges_before_request(cfg, con, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    seen: dict = {}
    out_png = _png(np.full((50, 60, 3), 200, np.uint8))
    e = get_editor(
        "qwen-image-edit", cfg, con, transport=httpx.MockTransport(_dashscope_ok(out_png, seen, con))
    )
    e.load()
    img = _img()
    out = e.edit(img, _mask(img), SPEC, -0.2, seed=3)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (out == 200).all()
    assert seen["cost_rows_at_post"] == 1  # budget ghi TRƯỚC request
    assert _cost_rows(con) == 1
    row = con.execute("SELECT provider, model, purpose, usd FROM api_cost").fetchone()
    assert row[:3] == ("dashscope", "qwen-image-edit", "causal-edit")
    assert row[3] == pytest.approx(cfg.causal.edit_usd)
    assert seen["auth"] == f"Bearer {FAKE_KEY}"
    assert seen["url"].startswith("https://dashscope-intl.aliyuncs.com/")
    content = seen["body"]["input"]["messages"][0]["content"]
    assert content[0]["image"].startswith("data:image/png;base64,")
    assert content[1]["text"] == SPEC.prompt(-0.2)
    assert e.calls == 1 and e.estimate_usd(img) == cfg.causal.edit_usd


def test_qwen_accepts_base64_result(cfg, con, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    b64 = base64.b64encode(_png(np.full((8, 8, 3), 77, np.uint8))).decode()

    def handler(request):
        return httpx.Response(200, json={"output": {"choices": [{"message": {"content": [
            {"image": f"data:image/png;base64,{b64}"}]}}]}})  # fmt: skip

    e = get_editor("qwen-image-edit", cfg, con, transport=httpx.MockTransport(handler))
    img = _img()
    out = e.edit(img, _mask(img), SPEC, 0.1, seed=0)  # tự load()
    assert out.shape == img.shape and (out == 77).all()


def test_qwen_budget_exceeded_no_request(cfg, con, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    tiny = dataclasses.replace(cfg, budget=dataclasses.replace(cfg.budget, monthly_usd=0.001))
    seen: dict = {}
    e = get_editor("qwen-image-edit", tiny, con, transport=httpx.MockTransport(_dashscope_ok(b"", seen)))
    e.load()
    img = _img()
    with pytest.raises(budget.BudgetExceeded):
        e.edit(img, _mask(img), SPEC, 0.3, seed=1)
    assert seen.get("n", 0) == 0
    assert _cost_rows(con) == 0 and e.calls == 0


def test_qwen_missing_key_unavailable(cfg, con):
    seen: dict = {}
    e = get_editor("qwen-image-edit", cfg, con, transport=httpx.MockTransport(_dashscope_ok(b"", seen)))
    with pytest.raises(BackendUnavailable, match="DASHSCOPE_API_KEY"):
        e.load()
    img = _img()
    with pytest.raises(BackendUnavailable):
        e.edit(img, _mask(img), SPEC, 0.3, seed=1)
    assert seen.get("n", 0) == 0 and _cost_rows(con) == 0


def test_qwen_error_never_leaks_key(cfg, con, monkeypatch, caplog, capsys):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    caplog.set_level(logging.DEBUG)

    def handler(request):
        return httpx.Response(401, json={"code": "InvalidApiKey", "message": "Invalid API-key provided."})

    e = get_editor("qwen-image-edit", cfg, con, transport=httpx.MockTransport(handler))
    img = _img()
    with pytest.raises(RuntimeError) as ei:
        e.edit(img, _mask(img), SPEC, 0.3, seed=1)
    assert "InvalidApiKey" in str(ei.value)
    captured = capsys.readouterr()
    for text in (str(ei.value), repr(ei.value), caplog.text, captured.out, captured.err, repr(vars(e))):
        assert FAKE_KEY not in text


def test_qwen_refuses_non_https_result_url(cfg, con, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    seen: dict = {"get": 0}

    def handler(request):
        if request.method == "GET":
            seen["get"] += 1
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"output": {"choices": [{"message": {"content": [
            {"image": "http://dashscope-result.test/out.png"}]}}]}})  # fmt: skip

    e = get_editor("qwen-image-edit", cfg, con, transport=httpx.MockTransport(handler))
    img = _img()
    with pytest.raises(RuntimeError, match="https"):
        e.edit(img, _mask(img), SPEC, 0.3, seed=1)
    assert seen["get"] == 0


def test_qwen_no_image_in_response_raises(cfg, con, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", FAKE_KEY)
    e = get_editor("qwen-image-edit", cfg, con,
                   transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))  # fmt: skip
    img = _img()
    with pytest.raises(RuntimeError, match="ảnh"):
        e.edit(img, _mask(img), SPEC, 0.3, seed=1)


# --- Gemini image (SDK giả) -----------------------------------------------------------------------------


def test_gemini_missing_key_unavailable(cfg, con, monkeypatch):
    fake = types.ModuleType("google.genai")
    monkeypatch.setitem(sys.modules, "google.genai", fake)
    with pytest.raises(BackendUnavailable, match="GEMINI_API_KEY"):
        get_editor("gemini-image", cfg, con).load()


def test_gemini_missing_sdk_unavailable(cfg, con, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(BackendUnavailable) as ei:
        get_editor("gemini-image", cfg, con).load()
    assert ei.value.extra == "cloud"
    assert FAKE_KEY not in str(ei.value)


def _fake_genai(log: list, con, png: bytes):
    class Part:
        @staticmethod
        def from_bytes(data, mime_type):
            return ("bytes", mime_type)

        @staticmethod
        def from_text(text):
            return ("text", text)

    class Models:
        def generate_content(self, model, contents, config):
            log.append(("gen", model, contents, config, _cost_rows(con)))
            part = types.SimpleNamespace(inline_data=types.SimpleNamespace(data=png, mime_type="image/png"),
                                         text=None)  # fmt: skip
            cand = types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]))
            return types.SimpleNamespace(candidates=[cand])

    gtypes = types.SimpleNamespace(Part=Part, GenerateContentConfig=lambda **kw: kw)
    genai = types.ModuleType("google.genai")
    genai.Client = lambda api_key: types.SimpleNamespace(models=Models())
    genai.types = gtypes
    tmod = types.ModuleType("google.genai.types")
    tmod.Part, tmod.GenerateContentConfig = Part, gtypes.GenerateContentConfig
    return genai, tmod


def test_gemini_charges_before_generate(cfg, con, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    log: list = []
    genai, tmod = _fake_genai(log, con, _png(np.full((30, 30, 3), 123, np.uint8)))
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", tmod)
    e = get_editor("gemini-image", cfg, con)
    e.load()
    img = _img()
    out = e.edit(img, _mask(img), SPEC, 0.4, seed=5)
    assert out.shape == img.shape and out.dtype == np.uint8 and (out == 123).all()
    ((_, model, contents, config, rows_at_call),) = log
    assert rows_at_call == 1  # budget ghi TRƯỚC generate_content
    assert model == registry.REGISTRY["gemini-image"].hf_id
    assert ("bytes", "image/png") in contents and ("text", SPEC.prompt(0.4)) in contents
    assert "IMAGE" in config["response_modalities"]
    row = con.execute("SELECT provider, model, purpose FROM api_cost").fetchone()
    assert row == ("gemini", "gemini-image", "causal-edit")
    assert e.calls == 1


def test_gemini_budget_exceeded_no_call(cfg, con, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    log: list = []
    genai, tmod = _fake_genai(log, con, b"")
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", tmod)
    tiny = dataclasses.replace(cfg, budget=dataclasses.replace(cfg.budget, monthly_usd=0.001))
    e = get_editor("gemini-image", tiny, con)
    e.load()
    img = _img()
    with pytest.raises(budget.BudgetExceeded):
        e.edit(img, _mask(img), SPEC, 0.4, seed=5)
    assert log == [] and e.calls == 0
