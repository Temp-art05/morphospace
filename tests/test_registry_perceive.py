import importlib
import subprocess
import sys

import pytest

from morphospace.models import registry

MODEL_STAGES = ["shots", "ocr", "asr", "embed_semantic", "embed_visual", "embed_multimodal", "audio",
                "segment", "quality", "saliency", "tagger"]  # fmt: skip


@pytest.mark.parametrize("stage", MODEL_STAGES)
def test_each_stage_has_a_spec(stage):
    assert registry.for_stage(stage), stage


@pytest.mark.parametrize("key", ["q-align", "brand-attention"])
def test_unverified_licence_is_blocked(key):
    with pytest.raises(registry.LicenceError, match="unverified"):
        registry.get(key)


def test_local_specs_declare_extra_and_size():
    for spec in registry.REGISTRY.values():
        if spec.stage and spec.local and spec.commercial_ok:
            assert spec.extra, spec.key
            assert spec.size_gb > 0, spec.key
            assert spec.version, spec.key


def test_old_constructor_still_works():
    s = registry.ModelSpec("x", "role", "hf/x", "MIT", True, 1.0)
    assert s.version == "" and s.extra == "" and s.stage == ""


def test_api_tagger_registered():
    assert registry.get("claude-sonnet").local is False
    assert any(s.key == "gemini-flash" for s in registry.for_stage("tagger"))


def test_backend_modules_import_without_heavy_libs():
    code = (
        "import sys, importlib, pkgutil\n"
        "import morphospace.perceive.backends as b\n"
        "for m in pkgutil.iter_modules(b.__path__):\n"
        "    importlib.import_module('morphospace.perceive.backends.' + m.name)\n"
        "bad = [k for k in ('torch', 'mlx', 'transformers', 'paddleocr', 'paddle', 'mlx_vlm', 'laion_clap',"
        " 'scenedetect', 'cv2', 'google.genai', 'anthropic') if k in sys.modules]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    importlib.import_module("morphospace.perceive.backends")
