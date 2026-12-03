"""MiniCPM5 routed experts through Int4MoeAffinePlugin (has_selection_bias=1) on real layer tensors vs an FP32 reference.
Run in the dev container: MINICPM5_MLX=/work/minicpm5/mlx python3 -m pytest -q -s test_minicpm5_moe_plugin.py"""
import os, sys
import pytest
from test_plugin_base import DEPENDENCIES_AVAILABLE, IMPORT_ERROR, PluginRunner, pf_float32, pf_int32
if DEPENDENCIES_AVAILABLE:
    import tensorrt as trt, torch
    from tensorrt_edgellm.checkpoint.flint_moe import repack_layer
_CKPT = os.environ.get("MINICPM5_MLX", "/work/minicpm5/mlx")
_E, _H, _I, _TOPK, _SCALE, _LOG2 = 160, 2048, 512, 16, 3.66, 4
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "flint_affine_moe"))

@pytest.fixture(autouse=True)
def require_deps():
    if not (DEPENDENCIES_AVAILABLE and os.path.isdir(_CKPT)):
        pytest.skip(f"deps or {_CKPT} missing: {IMPORT_ERROR}")

def _ref(h, W, router, bias):
    logits = h @ router.T
    sc = logits.sigmoid(); ti = (sc + bias).topk(_TOPK, -1)[1]; tw = sc.gather(1, ti)
    tw = tw / (tw.sum(-1, keepdim=True) + 1e-20) * _SCALE
    out = torch.zeros_like(h)
    for e in ti.unique().tolist():
        tt, kk = torch.where(ti == e)
        act = torch.nn.functional.silu(h[tt] @ W[0][e].T) * (h[tt] @ W[1][e].T)
        out.index_add_(0, tt, (act @ W[2][e].T) * tw[tt, kk, None])
    return logits, out

@pytest.mark.parametrize("layer", [1, 14, 27])
def test_plugin_matches_reference(layer):
    from flint_affine_lib import Ckpt, dequant_fp32
    ck = Ckpt(_CKPT); pre = f"model.layers.{layer}.mlp"
    tensors = repack_layer(lambda k: ck.get(k, "cpu"), layer, torch.device("cuda"))
    bias = ck.get(f"{pre}.gate.e_score_correction_bias").float()
    router = ck.get(f"{pre}.gate.weight").float()
    W = [dequant_fp32(ck.get(f"{pre}.switch_mlp.{p}.weight"), ck.get(f"{pre}.switch_mlp.{p}.scales"), ck.get(f"{pre}.switch_mlp.{p}.biases")) for p in ("gate_proj", "up_proj", "down_proj")]
    runner = PluginRunner()
    names = ["gu_q", "gu_s", "gu_bp", "dn_q", "dn_s", "dn_bp"]
    dts = [trt.int8, trt.float16, trt.float16] * 2
    runner.build(
        input_specs=[("router_logits", trt.float32, (-1, _E)), ("hidden", trt.float16, (-1, _H))],
        output_names=["y"], plugin_name="Int4MoeAffinePlugin", plugin_version="1",
        plugin_fields=[pf_int32("num_experts", _E), pf_int32("top_k", _TOPK), pf_int32("hidden_size", _H), pf_int32("moe_inter_size", _I),
                       pf_int32("activation_type", 0), pf_int32("quantization_group_size", 64), pf_int32("act_scale_log2", _LOG2),
                       pf_int32("norm_topk_prob", 1), pf_float32("routed_scaling_factor", _SCALE), pf_int32("has_selection_bias", 1)],
        profiles={"router_logits": ((1, _E), (8, _E), (64, _E)), "hidden": ((1, _H), (8, _H), (64, _H))},
        constant_specs=[(n, d, tuple(t.shape), t.cpu()) for n, d, t in zip(names, dts, tensors)] + [("sel_bias", trt.float32, (_E,), bias.cpu())],
        plugin_input_order=["router_logits", "hidden"] + names + ["sel_bias"])
    g = torch.Generator(device="cuda").manual_seed(7)
    for T in (1, 4, 26, 64):
        h = (torch.randn(T, _H, device="cuda", generator=g) * 1.0).half()
        logits, ref = _ref(h.float(), W, router, bias)
        y = torch.empty(T, _H, dtype=torch.float16, device="cuda")
        runner.execute({"router_logits": logits.contiguous(), "hidden": h.contiguous(), "y": y})
        rel = float((y.float() - ref).norm() / ref.norm())
        print(f"layer {layer} T={T} rel L2 {rel:.3e} finite {bool(torch.isfinite(y).all())} max|ref| {float(ref.abs().max()):.2f}")
        assert rel < 5e-3, (layer, T, rel)
