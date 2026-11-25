"""
cases.py - the test cases. One op per case, tiny tensors, fixed seed.

A case is a plain dict:

    {"name": "conv3x3", "op": "conv", "params": {...},
     "x": tensor, "w": tensor or None, "b": tensor or None,
     "flow": tensor or None, "warp": {...} or None,
     "act": {"kind": "prelu", "alpha": per-channel tensor} or None}

    python cases.py            # list them
"""

import torch
import torch.nn as nn

BS = 32   # MX block size


# =============================================================================
# Warp - the float spec of the DOF warp (the MX lib wraps it, it has no weights)
# =============================================================================

class Warp(nn.Module):
    """Backward warp: out[b,c,y,x] = bilinear(ref[b,c], x + flow_x, y + flow_y).

    flow [B,2,H,W] is a displacement in px, channel 0 = x. Border, as the HW
    answered (warp Q&A Q1, Q2, Q10): the whole sample position saturates to
    the frame, X in [0, W-1] and Y in [0, H-1], with no excess fraction kept,
    and the +1 neighbour of the last row / column is that row / column again
    (edge replication: zero motion returns the frame; no padding). Then x0 =
    floor(X), ax = X - x0; four neighbours weighted (1-ax)(1-ay) ... ax*ay.
    The HW team answered this for the far edges; their emulator, the
    reference (Q11), clamps the near edges (below 0) the same way, which is
    followed here (Q1 leaves the four-side symmetry open). float64, so with
    the flow on the 1/256 grid every weight is exact.
    """

    def forward(self, ref, flow):
        B, C, H, W = ref.shape
        f = flow.double()
        X = (torch.arange(W, dtype=torch.float64).view(1, 1, W) + f[:, 0]).clamp(0, W - 1)
        Y = (torch.arange(H, dtype=torch.float64).view(1, H, 1) + f[:, 1]).clamp(0, H - 1)
        x0, y0 = torch.floor(X), torch.floor(Y)
        ax, ay = X - x0, Y - y0
        x0, y0 = x0.long(), y0.long()
        flat = ref.double().reshape(B, C, H * W)
        out = torch.zeros(B, C, H, W, dtype=torch.float64)
        for dy, wy in ((0, 1 - ay), (1, ay)):
            for dx, wx in ((0, 1 - ax), (1, ax)):
                yy, xx = (y0 + dy).clamp(max=H - 1), (x0 + dx).clamp(max=W - 1)
                idx = (yy * W + xx).view(B, 1, -1)
                v = flat.gather(2, idx.expand(B, C, -1)).view(B, C, H, W)
                out += v * (wx * wy).unsqueeze(1)
        return out.to(ref.dtype)


# =============================================================================
# Case table
# =============================================================================
#
# conv  : x [B,Cin,H,W], w [O,Cin,k,k]
# convt : x [B,Cin,H,W], w [Cin,O,k,k]   (torch ConvTranspose2d layout)
# warp  : x = ref [B,C,H,W], flow [B,2,H,W] in px; static scales ref/out

P2 = 2.0 ** -5     # a power-of-two step: ref code == out code on a pure shift

CASES = {
    # --- conv -----------------------------------------------------------------
    "conv1x1":      dict(op="conv", x=(1, 4, 3, 32), w=(8, 4, 1, 1)),
    "conv3x3":      dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), padding=1),
    "conv3x3_p0":   dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3)),  # no padding
    "conv3x3_s2":   dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), padding=1,
                         stride=2),
    "conv3x3_d2":   dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), padding=2,
                         dilation=2),
    "conv3x3_bias": dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), padding=1,
                         bias=True),
    "conv3x3_p0_bias": dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), bias=True),
    # first (sensor) layer: integer input, per-tensor scale, no block exponent
    # (xblock_accum.in_mode "int" on ALG, is_input_layer on HW)
    "conv1x1_in":   dict(op="conv", x=(1, 4, 3, 32), w=(8, 4, 1, 1), input_layer=True),
    "conv3x3_in":   dict(op="conv", x=(1, 4, 6, 40), w=(8, 4, 3, 3), bias=True,
                         input_layer=True, x_scale=0.5),   # inside the int8 range
    # --- conv + activation folded into the PCU (PLA) ------------------------------
    # DOF-like: 16 -> 8 channels, 3x3, bias, per-channel PReLU slope. alpha 0 is
    # a ReLU, 1 an identity; the rest exercise the negative multiplier.
    "conv_prelu":   dict(op="conv", x=(1, 16, 6, 40), w=(8, 16, 3, 3), bias=True,
                         act=("prelu", (0.0, 0.25, 0.1, 1.0, 0.5, 0.05, 0.3, 0.2))),
    "conv_relu":    dict(op="conv", x=(1, 16, 6, 40), w=(8, 16, 3, 3), bias=True,
                         act=("prelu", (0.0,) * 8)),
    "conv_prelu_negb": dict(op="conv", x=(1, 16, 6, 40), w=(8, 16, 3, 3), bias=-1,
                            act=("prelu", (0.0, 0.25, 0.1, 1.0, 0.5, 0.05, 0.3, 0.2))),
    # --- conv, filters spread by a per-OC gain (w_gain, not powers of two) -----
    # 40x from the first filter to the last: SE=1 weights (xblock_accum
    # w_exp_bits 1, mx_config_npe_hw_exact_se1.json) re-round the small
    # filters at the register's code 0, where e4 keeps their own exponent.
    "conv_oc_gain": dict(op="conv", x=(1, 16, 6, 40), w=(8, 16, 3, 3), padding=1,
                         bias=True, w_gain=(1.0, 0.6, 0.35, 0.2, 0.12, 0.07, 0.04, 0.025)),
    # --- convT (HW: quantize compact, zero-insert, then a stride-1 conv) --------
    "convt_k3_s2":  dict(op="convt", x=(1, 4, 5, 16), w=(4, 8, 3, 3), stride=2,
                         padding=1, output_padding=1),
    "convt_k4_s2":  dict(op="convt", x=(1, 4, 5, 16), w=(4, 8, 4, 4), stride=2,
                         padding=1),
    # k2 s2 p0, the DOF convT as L61 gives it (the infer_dof test stand-in's
    # dense convT is k4 s2 p1: convt_k4_s2)
    "convt_k2_s2":  dict(op="convt", x=(1, 4, 5, 16), w=(4, 8, 2, 2), stride=2),
    # HW refuses output_padding != 0 (convt_k3_s2): the same layer without it,
    # and with kernel dilation
    "convt_k3_s2_op0": dict(op="convt", x=(1, 4, 5, 16), w=(4, 8, 3, 3), stride=2,
                            padding=1),
    "convt_k3_s2_d2": dict(op="convt", x=(1, 4, 5, 16), w=(4, 8, 3, 3), stride=2,
                           padding=1, dilation=2),
    # --- warp -----------------------------------------------------------------
    "warp_int_shift":  dict(op="warp", x=(1, 4, 5, 9), flow=("const", 3.0, -1.0),
                            ref_scale=P2, out_scale=P2),
    "warp_half_pixel": dict(op="warp", x=(1, 4, 4, 9), flow=("const", 0.5, 0.0),
                            ref_scale=P2, out_scale=P2),
    "warp_neg_frac":   dict(op="warp", x=(1, 4, 4, 8), flow=("const", -0.25, -0.75),
                            ref_scale=P2, out_scale=P2),
    "warp_oob":        dict(op="warp", x=(1, 4, 6, 10), flow=("const", -0.5, 0.5),
                            ref_scale=P2, out_scale=P2),
    "warp_subpix":     dict(op="warp", x=(1, 8, 6, 12), flow=("subpix", 3.0),
                            ref_scale=0.0331, out_scale=0.0137),
    # reference on the code lattice, codes 0..127: the range both ALG (int8)
    # and the HW emulator (uint8, no scale) hold the same, so these also run
    # on HW. W 40 / 56: not a multiple of 32 (the emulator's padding), 32 / 64:
    # a multiple. out step = ref step, as HW plans (QA Q9).
    "warp_u8_zero":    dict(op="warp", x=(1, 2, 5, 32), flow=("const", 0.0, 0.0),
                            ref=(0, 127), ref_scale=P2, out_scale=P2),
    "warp_u8_half":    dict(op="warp", x=(1, 2, 4, 40), flow=("const", 0.5, 0.0),
                            ref=(0, 127), ref_scale=P2, out_scale=P2),
    "warp_u8_oob":     dict(op="warp", x=(1, 2, 6, 40), flow=("const", -0.5, 0.5),
                            ref=(0, 127), ref_scale=P2, out_scale=P2),
    "warp_u8_subpix":  dict(op="warp", x=(1, 2, 6, 56), flow=("subpix", 3.0),
                            ref=(0, 127), ref_scale=0.0331, out_scale=0.0331),
    "warp_u8_subpix_w64": dict(op="warp", x=(1, 2, 6, 64), flow=("subpix", 3.0),
                               ref=(0, 127), ref_scale=0.0331, out_scale=0.0331),
}

TAGS = ("conv", "convt", "warp")


def _flow(shape, spec, gen):
    B, _, H, W = shape
    kind = spec[0]
    if kind == "const":
        f = torch.empty(B, 2, H, W)
        f[:, 0], f[:, 1] = spec[1], spec[2]
        return f
    if kind == "subpix":          # random, on the 1/256 grid
        f = (torch.rand(B, 2, H, W, generator=gen) * 2 - 1) * spec[1]
        return torch.round(f * 256) / 256
    raise ValueError(f"flow {kind!r}")


def to_grid(x, frac):
    """Snap x to the integer grid 2^-frac (round half away from zero).
    x * 2^frac is then an exact integer: an integer tensor, as HW receives it."""
    v = x.double() * 2.0 ** frac
    return (torch.sign(v) * torch.floor(v.abs() + 0.5) / 2.0 ** frac).to(x.dtype)


def build(name, seed=0, x_frac=None):
    """Case name -> case dict with its tensors filled in.

    x_frac=None: float input (what the MX lib sees in training).
    x_frac=F   : integer input - x snapped to the grid 2^-F, as the NPE gets
                 it from the previous layer. Both sides get the same tensor.
    """
    spec = dict(CASES[name])
    gen = torch.Generator().manual_seed(seed)
    if "ref" in spec:             # warp reference on the code lattice: codes lo..hi
        lo, hi = spec.pop("ref")
        codes = torch.randint(lo, hi + 1, spec.pop("x"), generator=gen)
        x = codes.float() * spec["ref_scale"]
    else:
        x = torch.randn(spec.pop("x"), generator=gen) * spec.pop("x_scale", 1.0)
    case = {"name": name, "op": spec.pop("op"),
            "x": x if x_frac is None else to_grid(x, x_frac), "x_frac": x_frac,
            "w": None, "b": None, "flow": None, "warp": None, "act": None}
    case["input_layer"] = bool(spec.pop("input_layer", False))
    act = spec.pop("act", None)
    if act is not None:           # ("prelu", per-channel slopes)
        case["act"] = {"kind": act[0], "alpha": torch.tensor(act[1])}
    if case["op"] in ("conv", "convt"):
        w_shape = spec.pop("w")
        case["w"] = torch.randn(w_shape, generator=gen) * 0.1
        gain = spec.pop("w_gain", None)     # per output channel (conv only)
        if gain is not None:
            case["w"] = case["w"] * torch.tensor(gain).view(-1, 1, 1, 1)
        bias = spec.pop("bias", False)      # True, or -1: all-negative bias
        if bias:
            o = w_shape[0] if case["op"] == "conv" else w_shape[1]
            case["b"] = torch.randn(o, generator=gen) * 0.1
            if bias == -1:
                case["b"] = -case["b"].abs()
        case["params"] = {"stride": 1, "padding": 0, "dilation": 1, **spec}
    else:
        case["flow"] = _flow(case["x"].shape, spec.pop("flow"), gen)
        case["warp"] = {"ref_scale": spec.pop("ref_scale"),
                        "out_scale": spec.pop("out_scale")}
        case["params"] = spec
    return case


def warp_case(name, codes, flow, ref_scale, out_scale):
    """A warp case built by hand: reference codes [B,C,H,W] (any integer or
    float values, on the code grid of `ref_scale`) and flow [B,2,H,W] in px.
    Same dict as build() gives, for test vectors a table entry cannot hold."""
    return {"name": name, "op": "warp", "x": codes.double().float() * ref_scale,
            "x_frac": None, "w": None, "b": None, "flow": flow.float(),
            "warp": {"ref_scale": ref_scale, "out_scale": out_scale},
            "act": None, "input_layer": False, "params": {}}


def const_flow(B, H, W, fx, fy):
    """A flow [B,2,H,W] moving every pixel by (fx, fy) px, as a table entry's
    ("const", fx, fy), for hand-built warp cases."""
    return _flow((B, 2, H, W), ("const", fx, fy), None)


def select(arg):
    """'-m' value -> case names: a case name, an op tag, or 'all'."""
    if arg == "all":
        return list(CASES)
    if arg in TAGS:
        return [n for n, c in CASES.items() if c["op"] == arg]
    if arg in CASES:
        return [arg]
    raise SystemExit(f"unknown case {arg!r}; have all, {', '.join(TAGS)}, "
                     f"{', '.join(CASES)}")


if __name__ == "__main__":
    for n, c in CASES.items():
        print(f"  {n:<16} {c}")
