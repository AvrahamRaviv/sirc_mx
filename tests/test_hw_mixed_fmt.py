"""Mixed-precision MXINT on the HW conv path: a_elem_format != w_elem_format
(e.g. int4 acts x int8 weights). Each product lands on 2^(Ea - mb_a + Ew - mb_w)."""
import json
import os
import sys
import tempfile

import pytest
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "/Users/avrahamraviv/PycharmProjects")
sys.path.insert(0, "/home/avrahamra/PycharmProjects")

import test_hw_w_pc as T
from microxcaling.mx.mx_ops import quantize_mx_op
from microxcaling.mx.specs import finalize_mx_specs
from fixed_point.mx_fixed_point_hw import (_compute_min_shift_exp, calibrate_hw_grids,
                                           hw_fxp_conv2d, static_shift_of, two_bias_of)
from mx_quantizer import MXQuantizer

PAIRS = [("int4", "int8"), ("int5", "int8"), ("int6", "int8"), ("int8", "int4")]
SP = finalize_mx_specs({"block_size": 32, "scale_bits": 8, "shared_exp_method": "max",
                        "custom_cuda": False, "w_elem_format": "int8",
                        "a_elem_format": "int8"})


def _q(x, fmt, axes, flat=False):
    if flat:
        return quantize_mx_op(x.reshape(x.shape[0], -1), SP, elem_format=fmt,
                              axes=[1], block_size=32).reshape(x.shape)
    return quantize_mx_op(x, SP, elem_format=fmt, axes=axes, block_size=32)


def test_two_bias():
    assert two_bias_of("int8") == 12 == two_bias_of("int8", "int8")
    assert two_bias_of("int4", "int8") == 8
    assert two_bias_of("int5", "int8") == 9
    assert static_shift_of(-20, "int4", "int8") == 12


@pytest.mark.parametrize("npe", [True, False])
@pytest.mark.parametrize("a_fmt,w_fmt", PAIRS)
def test_kernel_exact(a_fmt, w_fmt, npe):
    """On the finest product grid with a wide word the int MAC is exact: it
    equals the float conv of the two fake-quantized operands."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 32, 5, 64, generator=g)
    w = torch.randn(8, 32, 3, 3, generator=g) * 0.1
    if npe:
        qi, qw = _q(x, a_fmt, [3]), _q(w, w_fmt, None, flat=True)
        blk = dict(act_blockify="xblock", weight_blockify="flatten")
    else:
        qi, qw = _q(x, a_fmt, [1]), _q(w, w_fmt, [1])
        blk = {}
    e_min = _compute_min_shift_exp(qi, qw, 32, fmt=a_fmt, w_fmt=w_fmt, **blk)
    out = hw_fxp_conv2d(qi, qw, None, e_min, 32, bits=60, padding=1,
                        fmt=a_fmt, w_fmt=w_fmt, **blk)
    ref = F.conv2d(qi.double(), qw.double(), padding=1)
    assert torch.equal(out.double(), ref.to(out.dtype).double())


def _model(a_fmt, w_fmt, **xb):
    tmp = tempfile.mkdtemp()
    sp = {"w_elem_format": w_fmt, "a_elem_format": a_fmt, "block_size": 32,
          "custom_cuda": False, "xblock_accum": T._xb(**xb)}
    cfg = {"mx_specs": sp, "layers": ["op"], "ptq": False, "measure_error": False}
    with open(os.path.join(tmp, "mx_config.json"), "w") as f:
        json.dump(cfg, f)
    model = MXQuantizer(save_dir=tmp).quant(T._Net())
    calibrate_hw_grids(model, T._data(), num_batches=4, verbose=0)
    return model


@pytest.mark.parametrize("wq", [{}, {"w_quant": "int_pc"}])
def test_layer_act_bits_sweep(wq):
    """int8 weights, acts int4..int8: runs, no saturation, error shrinks with
    act bits and int8/int8 is unchanged by the split."""
    x = T._data(1, seed=9)[0]
    with torch.no_grad():
        ref = T._Net().op(x)
    errs = {}
    for a in ("int4", "int5", "int6", "int8"):
        model = _model(a, "int8", static_shift_bits=7, **wq)
        out = T._run(model, x)
        assert int(model.op._sat_seen_life) == 0
        errs[a] = ((out - ref).norm() / ref.norm()).item()
    assert errs["int4"] > errs["int5"] > errs["int6"] > errs["int8"], errs
    assert errs["int8"] < 0.02 and errs["int4"] < 0.25, errs


@pytest.mark.parametrize("prelu", [False, True])
@pytest.mark.parametrize("wq", [{}, {"w_quant": "int_pc"}])
def test_acc_bits_match_the_kernel_word(wq, prelu):
    """report_acc_bits' final word equals the python kernel's int64
    accumulator max; the bound is >= it."""
    from fixed_point.mx_fixed_point_hw import report_acc_bits, track_acc_bits, _signed_bits
    model = T._model(net=T._Net(prelu=prelu), **wq)
    hw = T._hw(model)
    track_acc_bits(model)
    worst = 0
    for x in T._data(3, seed=4):
        T._run(model, x)
        worst = max(worst, int(hw._last_acc.abs().max()))
    r = report_acc_bits(model)
    (row,) = r.values()
    assert row["final"] == _signed_bits(worst), (row, worst)
    assert row["bound"] >= row["final"] and row["spare"] == 48 - row["bound"]
    track_acc_bits(model, on=False)
    assert hw._acc_bits_life is None


def test_acc_bits_survive_replicas():
    """DataParallel-style replica (shallow __dict__ copy) updates the original."""
    import copy
    from fixed_point.mx_fixed_point_hw import report_acc_bits, track_acc_bits
    model = T._model()
    track_acc_bits(model)
    rep = copy.copy(model.op)            # replica shares __dict__ values
    rep.__dict__ = model.op.__dict__.copy()
    model.eval(); rep.eval()
    with torch.no_grad():
        rep(T._data(1)[0])
    (row,) = report_acc_bits(model).values()
    assert row["calls"] == 1 and row["final"] > 1


def test_acc_bits_paths():
    """Train mode is tracked too and named in the report."""
    from fixed_point.mx_fixed_point_hw import report_acc_bits, track_acc_bits
    model = T._model(train_path="fast")
    track_acc_bits(model)
    model.train()
    with torch.no_grad():
        model(T._data(1)[0])
    model.eval()
    with torch.no_grad():
        model(T._data(1)[0])
    (row,) = report_acc_bits(model).values()
    assert row["paths"] == {"forward": 2, "train_fast": 1, "hw": 1}, row
    assert row["calls"] == 2 and row["final"] > 1


# --- w_pc_exp_span: dead filters ---------------------------------------------

@pytest.mark.parametrize("scale", ["free", "pot"])
def test_w_pc_exp_span_caps_dead_filters(scale):
    from fixed_point.mx_fixed_point_hw import w_pc_params, w_pc_quant
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 16, 3, 3, generator=g) * 0.1
    w[3] = 4.9e-39                       # dead filter (float32 denormal)
    w[5] = 0.0                           # all-zero filter
    _, _, k0 = w_pc_params(w, scale=scale)
    assert int(k0.max() - k0.min()) > 100
    frac, M, k = w_pc_params(w, scale=scale, exp_span=8)
    assert int(k.max() - k.min()) <= 8
    qk, gain = w_pc_quant(w, frac, M, k)
    assert qk[3].abs().max() == 0 and qk[5].abs().max() == 0
    # live filters unchanged
    f0, M0, _ = w_pc_params(w, scale=scale)
    live = [0, 1, 2, 4, 6, 7]
    assert torch.equal(M[live], M0[live]) and torch.equal(k[live], k0[live])


def test_w_pc_exp_span_cuts_accumulator_bits():
    """A dead filter drags e_layer_min ~120 bits down, so the headroom floor
    binds and the word runs at the top of its 48 bits (DOF convs.2.x); the
    span cap puts the layer back on the live filters' grid, output unchanged."""
    from fixed_point.mx_fixed_point_hw import report_acc_bits, track_acc_bits
    out, bits = {}, {}
    for span in (None, 8):
        net = T._Net()
        with torch.no_grad():
            net.op.weight[2] = 4.9e-39
        model = T._model(net=net, w_quant="int_pc", acc_headroom_bits=2,
                         **({} if span is None else {"w_pc_exp_span": span}))
        track_acc_bits(model)
        x = T._data(1, seed=9)[0]
        out[span] = T._run(model, x)
        (row,) = report_acc_bits(model).values()
        bits[span] = row["bound"]
    assert bits[None] >= 46, bits        # the headroom floor binds at the top of 48
    assert bits[8] < 40, bits
    rel = ((out[8] - out[None]).norm() / out[None].norm()).item()
    assert rel < 0.01, rel


def test_acc_bits_formula():
    """1 + m_a + m_w + 15 + ceil(log2 N) for int8 MX acts x int_pc weights;
    int4 acts drop 4; the bound stays within formula + kspr + 2 (MX
    re-extraction of the int weights)."""
    import math
    from fixed_point.mx_fixed_point_hw import acc_bits_formula, report_acc_bits, track_acc_bits
    for a, want_m in (("int8", 7), ("int4", 3)):
        model = _model(a, "int8", w_quant="int_pc")
        fx = acc_bits_formula(model.op)
        n = T.CIN * 9
        assert fx["n"] == n and fx["m_a"] == want_m and fx["m_w"] == 7
        assert fx["formula"] == 1 + want_m + 7 + 15 + math.ceil(math.log2(n))
        track_acc_bits(model)
        T._run(model, T._data(1, seed=9)[0])
        (r,) = report_acc_bits(model).values()
        assert r["excess"] <= r["w_k_spread"] + 2, r
