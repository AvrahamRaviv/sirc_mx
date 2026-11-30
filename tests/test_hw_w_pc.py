"""Per-channel int8 weights on the HW conv path (xblock_accum.w_quant 'int_pc').

Each output channel o: q = clamp(round(w / s_o), +-127), s_o = M_o * 2^(k_o -
frac). The kernel gets q * 2^k_o (exact on its MX lattice, no weight
register); with w_pc_scale 'free' the residual M_o * 2^-frac is the PCU
multiply (one bin, or merged into the PLA bins); 'pot' has M_o = 1. Expected
values are computed here from that rule, independently of the lib."""
import json
import os
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, "/Users/avrahamraviv/PycharmProjects")
sys.path.insert(0, "/home/avrahamra/PycharmProjects")

from fixed_point.hw_grids import check_hw_grid, load_hw_grids
from fixed_point.mx_fixed_point import normalize_xblock_accum
from fixed_point.mx_fixed_point_hw import (calibrate_hw_grids, export_hw_grids,
                                           w_pc_params, w_pc_quant, w_pc_scale_ideal)
from mx_quantizer import MXQuantizer

O, CIN = 8, 16
# 40x from the first filter to the last (configs/cases.py conv_oc_gain)
GAIN = torch.tensor([1.0, 0.6, 0.35, 0.2, 0.12, 0.07, 0.04, 0.025]).view(-1, 1, 1, 1)
SLOPES = [0.0, 0.25, 0.1, 1.0, 0.5, 0.05, 0.3, 0.2]


class _Net(nn.Module):
    def __init__(self, prelu=False, convT=False, bias=True):
        super().__init__()
        g = torch.Generator().manual_seed(5)
        if convT:
            c = nn.ConvTranspose2d(CIN, O, 4, stride=2, padding=1, bias=bias)
            w = torch.randn(CIN, O, 4, 4, generator=g) * 0.1 * GAIN.view(1, -1, 1, 1)
        else:
            c = nn.Conv2d(CIN, O, 3, padding=1, bias=bias)
            w = torch.randn(O, CIN, 3, 3, generator=g) * 0.1 * GAIN
        with torch.no_grad():
            c.weight.copy_(w)
            if bias:
                c.bias.copy_(torch.randn(O, generator=g) * 0.05)
        if prelu:
            act = nn.PReLU(O)
            with torch.no_grad():
                act.weight.copy_(torch.tensor(SLOPES))
            c = nn.Sequential(c, act)
        self.op = c

    def forward(self, x):
        return self.op(x)


def _data(n=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, CIN, 6, 40, generator=g) for _ in range(n)]


def _xb(**xb):
    return {"enabled": True, "mode": "hw_fixed_point", "bits": 48, "backend": "python",
            "sat_mode": "per_product", "e_layer_min": None, "out_window": "infer",
            "out_round": "nearest", "weight_blockify": "flatten", "act_blockify": "xblock",
            "in_exp_bits": 4, "in_exp_mode": "infer", "convT": "hw", "verbose": 0,
            "acc_headroom_bits": 2, **xb}


def _write_cfg(hw_grids=None, layers=("op",), **xb):
    tmp = tempfile.mkdtemp()
    sp = {"w_elem_format": "int8", "a_elem_format": "int8", "block_size": 32,
          "custom_cuda": False, "xblock_accum": _xb(**xb)}
    cfg = {"mx_specs": sp, "layers": list(layers), "ptq": False, "measure_error": False}
    if hw_grids is not None:
        cfg["hw_grids"] = hw_grids
    with open(os.path.join(tmp, "mx_config.json"), "w") as f:
        json.dump(cfg, f)
    return tmp


def _model(net=None, calibrate=True, hw_grids=None, **xb):
    net = net or _Net()
    layers = ("op.0",) if isinstance(net.op, nn.Sequential) else ("op",)
    model = MXQuantizer(save_dir=_write_cfg(hw_grids, layers, **xb)).quant(net)
    if calibrate:
        calibrate_hw_grids(model, _data(), num_batches=4, verbose=0)
    return model


def _hw(model):
    return model.op[0] if isinstance(model.op, nn.Sequential) else model.op


def _run(model, x):
    model.eval()
    _hw(model)._tap_acc = True
    with torch.no_grad():
        return model(x)


def _ref_q(w, scale="free", mult_bits=8):
    """Independent per-channel quantization: (q, s) with s >= max|w_o| / 127."""
    amax = w.reshape(w.shape[0], -1).abs().amax(1).double()
    ideal = amax / 127
    if scale == "pot":
        s = 2.0 ** torch.ceil(torch.log2(ideal))
    else:
        frac = mult_bits - 2
        k = torch.floor(torch.log2(ideal))
        M = torch.ceil(ideal / 2.0 ** k * 2 ** frac)
        s = M * 2.0 ** (k - frac)
    q = torch.floor(w.double().abs() / s.view(-1, 1, 1, 1) + 0.5) * w.double().sign()
    return q.clamp(-127, 127), s


# --- config -------------------------------------------------------------------

def test_defaults_keep_mx():
    cfg = normalize_xblock_accum({"mode": "hw_fixed_point"})
    assert cfg["w_quant"] == "mx" and cfg["w_pc_scale"] == "free"


@pytest.mark.parametrize("bad", [{"w_quant": "int"}, {"w_pc_scale": "x"},
                                 {"w_pc_calib": "p99"}, {"w_pc_mult_bits": 2},
                                 {"w_quant": "int_pc", "in_exp_bits": 4,
                                  "in_exp_mode": "infer", "w_exp_bits": 1}])
def test_bad_config_raises(bad):
    with pytest.raises(ValueError):
        normalize_xblock_accum({"mode": "hw_fixed_point", **bad})


def test_grid_keys_checked():
    base = {"e_layer_min": -20, "e_qa_out": -10}
    check_hw_grid("a", {**base, "w_pc_frac": 6, "w_pc_mult": [64, 100], "w_pc_exp": [-9, -8]})
    with pytest.raises(ValueError):
        check_hw_grid("a", {**base, "w_pc_frac": 6, "w_pc_mult": [64]})
    with pytest.raises(ValueError):
        check_hw_grid("a", {**base, "w_pc_frac": 6, "w_pc_mult": [64], "w_pc_exp": [1, 2]})


# --- the quantizer ------------------------------------------------------------

@pytest.mark.parametrize("scale", ["free", "pot"])
def test_params_match_independent_rule(scale):
    w = _Net().op.weight.detach()
    frac, M, k = w_pc_params(w, scale=scale)
    s = M.double() * 2.0 ** (k - frac).double()
    q_ref, s_ref = _ref_q(w, scale)
    assert torch.equal(s, s_ref)
    ideal = w.reshape(O, -1).abs().amax(1).double() / 127
    assert (s >= ideal).all()
    assert (s < ideal * (2.0 if scale == "pot" else 1 + 2.0 ** -6)).all()
    qk, gain = w_pc_quant(w, frac, M, k)
    q = qk.double() / 2.0 ** k.double().view(-1, 1, 1, 1)
    assert torch.equal(q, q_ref)
    assert q.abs().max() <= 127 and torch.equal(q, q.round())
    if scale == "pot":
        assert torch.equal(gain, torch.ones(O, dtype=torch.float64))
    else:
        assert (M >= 64).all() and (M <= 127).all() and frac == 6


def test_zero_filter_and_carry():
    w = torch.zeros(3, 4, 1, 1)
    w[1, 0] = 127 * 2.0 ** -5          # ideal s = 2^-5 exactly: M = 64, no carry
    w[2, 0] = 127 * (2.0 ** -4 - 1e-9)  # ideal just below 2^-4: ceil carries
    frac, M, k = w_pc_params(w)
    assert M.tolist() == [64, 64, 64] and k.tolist()[1:] == [-5, -4]
    qk, gain = w_pc_quant(w, frac, M, k)
    assert qk[0].abs().max() == 0


def test_mse_calib_not_worse_than_max():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 64, generator=g)
    w[:, 0] *= 8                         # one outlier per filter
    err = {}
    for calib in ("max", "mse"):
        s = w_pc_scale_ideal(w, calib=calib)
        q = torch.floor(w.double().abs() / s.view(-1, 1) + 0.5).clamp(max=127) * w.sign()
        err[calib] = ((q * s.view(-1, 1) - w.double()) ** 2).sum(1)
    assert (err["mse"] <= err["max"] + 1e-12).all() and (err["mse"] < err["max"]).any()


# --- the layer ----------------------------------------------------------------

def _float_ref(model, x, prelu=False):
    """conv(qi, q * s) + b in float64, qi the layer's own MX input."""
    m = _hw(model)
    q, s = _ref_q(m._hw_weight().detach())
    y = F.conv2d(m._last_qi.double(), q * s.view(-1, 1, 1, 1),
                 None if m.bias is None else m.bias.double(), padding=1)
    if prelu:
        a = torch.tensor(SLOPES, dtype=torch.float64).view(1, -1, 1, 1)
        y = torch.where(y >= 0, y, y * a)
    return y


@pytest.mark.parametrize("win", ["infer", "off"])
def test_free_matches_per_channel_float(win):
    model = _model(w_quant="int_pc", out_window=win)
    x = _data(1, seed=9)[0]
    out = _run(model, x).double()
    ref = _float_ref(model, x)
    m = _hw(model)
    tol = 2.0 ** m.e_qa_out if win != "off" else 2.0 ** (m.e_layer_min + 1)
    # window: nearest on the output grid + the bias' half-up grid rounding;
    # PLA-free PCU bias on 2^(e_acc - frac)
    assert (out - ref).abs().max() <= tol * 1.01
    # kernel weight: q * 2^k, exactly
    frac, M, k = m.w_pc_params()
    q = m._last_qw.double() / 2.0 ** k.double().view(-1, 1, 1, 1)
    assert torch.equal(q, q.round()) and q.abs().max() <= 127


def test_prelu_composite_bins():
    model = _model(net=_Net(prelu=True), w_quant="int_pc", pla="infer", pla_bias="bins")
    x = _data(1, seed=9)[0]
    out = _run(model, x).double()
    ref = _float_ref(model, x, prelu=True)
    m = _hw(model)
    # slope * M rounded to an int, as plain PLA rounds slope * 2^frac: an
    # error <= 1/2 of M >= 64, so <= |pre-activation| / 128
    z = _float_ref(model, x)
    tol = 2.0 ** m.e_qa_out * 1.01 + z.abs() / 128
    assert ((out - ref).abs() <= tol).all()
    pla = m.pla_params()
    frac, M, _ = m.w_pc_params()
    assert pla.frac == frac and torch.equal(pla.m_pos, M)


def test_pot_no_pcu():
    model = _model(w_quant="int_pc", w_pc_scale="pot")
    m = _hw(model)
    frac, M, k = m.w_pc_params()
    assert frac == 0 and (M == 1).all()
    x = _data(1, seed=9)[0]
    out = _run(model, x).double()
    q, s = _ref_q(m._hw_weight().detach(), "pot")
    ref = F.conv2d(m._last_qi.double(), q * s.view(-1, 1, 1, 1), m.bias.double(), padding=1)
    assert (out - ref).abs().max() <= 2.0 ** m.e_qa_out * 1.01


def test_beats_se1_on_spread_filters():
    """The motivating case: filters 40x apart. SE=1 MX weights zero or coarsen
    the small filters; per-channel int8 keeps 7 bits on each."""
    x = _data(1, seed=9)[0]
    net = _Net()
    with torch.no_grad():
        f = net(x).double()
    errs = {}
    for name, xb in (("se1", dict(w_exp_bits=1)), ("int_pc", dict(w_quant="int_pc")),
                     ("mx_e4", {})):
        out = _run(_model(net=_Net(), **xb), x).double()
        errs[name] = ((out - f) ** 2).mean().item()
    assert errs["int_pc"] < errs["se1"]
    assert errs["int_pc"] < errs["mx_e4"] * 2


@pytest.mark.parametrize("prelu", [False, True])
def test_grids_roundtrip(prelu):
    xb = dict(w_quant="int_pc", pla="infer" if prelu else "off")
    model = _model(net=_Net(prelu=prelu), **xb)
    x = _data(1, seed=9)[0]
    out1 = _run(model, x)
    grids = export_hw_grids(model)
    entry = grids["op.0" if prelu else "op"]
    assert {"w_pc_frac", "w_pc_mult", "w_pc_exp"} <= set(entry)
    assert "e_base_w" not in entry and "e_base_a" in entry
    if prelu:
        assert entry["pla_m_pos"] == entry["w_pc_mult"]
        assert entry["pla_frac"] == entry["w_pc_frac"]
    # inference from the config only: the weights' own params are not used
    m2 = _model(net=_Net(prelu=prelu), calibrate=False, hw_grids=grids, **xb)
    assert _hw(m2)._w_pc_grid is not None
    out2 = _run(m2, x)
    assert torch.equal(out1, out2)
    load_hw_grids(os.path.join(_write_cfg(grids, **xb), "mx_config.json"))
    assert _hw(m2).w_pc_params()[1].tolist() == entry["w_pc_mult"]


def test_stale_pla_grid_refused():
    xb = dict(w_quant="int_pc", pla="infer")
    model = _model(net=_Net(prelu=True), **xb)
    grids = export_hw_grids(model)
    grids["op.0"]["pla_m_pos"] = [64] * O          # a PLA-only grid: no gain
    m2 = _model(net=_Net(prelu=True), calibrate=False, hw_grids=grids, **xb)
    with pytest.raises(ValueError, match="composite"):
        _run(m2, _data(1)[0])


def test_w_pc_grid_needs_int_pc():
    grids = export_hw_grids(_model(w_quant="int_pc"))
    with pytest.raises(ValueError, match="w_quant"):
        _model(calibrate=False, hw_grids=grids)


def test_convT_hw_path():
    net = _Net(convT=True)
    model = _model(net=net, w_quant="int_pc")
    x = _data(1, seed=9)[0]
    out = _run(model, x).double()
    assert _hw(model).w_pc_params()[1].numel() == O   # per convT output channel
    flt = _Net(convT=True)
    with torch.no_grad():
        ref = flt(x).double()
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.02


def test_train_free_needs_fast():
    model = _model(w_quant="int_pc")
    model.train()
    with pytest.raises(NotImplementedError, match="fast"):
        model(_data(1)[0])
    model = _model(w_quant="int_pc", train_path="fast", out_window="always")
    model.train()
    y = model(_data(1)[0])
    y.square().sum().backward()
    assert model.op.weight.grad is not None and model.op.weight.grad.abs().sum() > 0


def test_mx_default_unchanged():
    """w_quant 'mx' (explicit) is the default path, bit for bit."""
    x = _data(1, seed=9)[0]
    a = _run(_model(), x)
    b = _run(_model(w_quant="mx", w_pc_scale="pot"), x)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="triton needs CUDA")
@pytest.mark.parametrize("prelu", [False, True])
def test_triton_matches_python(prelu):
    x = _data(1, seed=9)[0].cuda()
    outs = []
    for backend in ("python", "triton"):
        model = _model(net=_Net(prelu=prelu), w_quant="int_pc", backend=backend,
                       pla="infer" if prelu else "off").cuda()
        outs.append(_run(model, x))
    assert torch.equal(outs[0], outs[1])
