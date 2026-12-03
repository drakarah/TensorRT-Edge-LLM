"""Tree attention (spec-decode verify path) at MiniCPM5's shape: 32 query heads over 2 KV heads, head 128 (GQA group 16)."""
import pytest
import test_attention_plugin as t


@pytest.mark.parametrize("seq_len", [4, 8])
@pytest.mark.parametrize("q,kv", [(8, 8), (32, 8), (32, 2)])
def test_tree_attention_gqa(seq_len, q, kv):
    saved = dict(t.BASE)
    try:
        t.BASE.update(num_q_heads=q, num_kv_heads=kv)
        t._tree_attention_rounds(seq_len=seq_len)
    finally:
        t.BASE.clear(); t.BASE.update(saved)
