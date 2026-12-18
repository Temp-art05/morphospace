import unicodedata

import pytest
from conftest import make_color_png

from morphospace.perceive import bench


def test_cer_wer_basic():
    assert bench.cer("xin chào", "xin chao") == pytest.approx(1 / 8)
    assert bench.wer("tải app ngay hôm nay", "tải ngay hôm nay") == pytest.approx(1 / 5)
    assert bench.cer("", "") == 0.0


def test_nfc_composed_vs_decomposed():
    ref = unicodedata.normalize("NFC", "Tiếng Việt")
    hyp = unicodedata.normalize("NFD", "Tiếng Việt")
    assert ref != hyp
    assert bench.cer(ref, hyp) == 0.0


def test_normalise_keeps_diacritics_and_strip_punct():
    assert bench.normalise("  Xin   CHÀO! ") == "xin chào!"
    assert bench.normalise("Xin chào!", strip_punct=True) == "xin chào"


class StubOcr:
    key = model = "stub-ocr"
    model_version = "1"
    calls = 0

    def __init__(self, texts):
        self.texts = texts

    def load(self):
        pass

    def unload(self):
        pass

    def read(self, image):
        self.calls += 1
        return [{"text": self.texts[self.calls - 1], "confidence": 1.0, "box": [0, 0, 1, 1]}]


def test_bench_ocr_dir_and_store(tmp_path, con, ms_root):
    d = tmp_path / "ocr"
    for name, txt in [("a", "giảm giá"), ("b", "tải ngay"), ("c", "miễn phí")]:
        make_color_png(d / f"{name}.png", [((200, 0, 0), 1.0)])
        (d / f"{name}.txt").write_text(txt + "\n")
    rep = bench.run_bench(con, "ocr", d, StubOcr(["giảm giá", "tải ngây", "miễn phí"]))
    assert rep.n == 3
    assert rep.cer == pytest.approx(1 / (8 + 8 + 8))
    assert rep.worst[0][0] == "b.png"
    assert con.execute("SELECT count(*) FROM bench_result").fetchone()[0] == 3
    assert con.execute("SELECT count(*) FROM model_run WHERE kind = 'perceive-bench'").fetchone()[0] == 1


def test_labels_tsv(tmp_path):
    d = tmp_path / "asr"
    d.mkdir()
    (d / "x.wav").write_bytes(b"")
    (d / "labels.tsv").write_text("x.wav\txin chào các bạn\n# chú thích\n")
    items = bench.load_items(d, "asr")
    assert [(p.name, t) for p, t in items] == [("x.wav", "xin chào các bạn")]


def test_bench_asr_with_fake(tmp_path, con):
    import wave

    import numpy as np

    d = tmp_path / "asr"
    d.mkdir()
    with wave.open(str(d / "x.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.sin(np.arange(16000) / 5) * 8000).astype(np.int16).tobytes())
    (d / "x.txt").write_text("xin chào")
    from morphospace.perceive.fakes import FakeAsr

    rep = bench.run_bench(con, "asr", d, FakeAsr())
    assert rep.n == 1 and rep.cer == 0.0
