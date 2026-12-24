"""Mọi phần của đoạn văn phải được embed, kể cả phần vượt giới hạn token của mô hình (không cần DB)."""

import numpy as np

from src.knowledge.ingest import EMBED_WINDOW_CHARS, _windows, embed_sections


class WordEmbedder:
    """Embedder giả: chỉ đọc EMBED_WINDOW_CHARS + 50 ký tự đầu, giống mô hình thật bị cắt token."""
    vocab = ["đầu", "cuối"]

    def embed(self, texts):
        return [[1.0] + [float(w in t[:EMBED_WINDOW_CHARS + 50]) for w in self.vocab] for t in texts]


def test_windows_cover_whole_text_and_terminate():
    words = [f"tu{i}" for i in range(500)]
    wins = _windows(" ".join(words))
    assert max(map(len, wins)) <= EMBED_WINDOW_CHARS
    assert set(words) <= {w for win in wins for w in win.split()}
    assert _windows("ngắn") == ["ngắn"]
    assert len(_windows("x" * 1000)) > 1  # không có khoảng trắng vẫn kết thúc


def test_tail_of_long_section_affects_vector():
    long = "đầu " + "x " * 600 + "cuối"
    vec, short = np.array(embed_sections(WordEmbedder(), [("H", long), ("H", "đầu")]))
    assert vec[2] > 0 and short[2] == 0
    assert np.isclose(np.linalg.norm(vec), 1)
