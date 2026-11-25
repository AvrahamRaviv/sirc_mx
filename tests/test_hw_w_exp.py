"""SE=1 weights on the HW conv path (xblock_accum.w_exp_bits).

The weight shared-exponent register keeps 2^w_exp_bits codes above e_base_w
(w_exp_bits 1: codes 0 and 1), max anchored, while the activations keep
in_exp_bits. A weight block below the base sits at code 0 and its elements
round ONCE, from the float weight, at that step. A weight block above the
top raises in eval whatever `overflow` says; a min-anchored register raises
naming in_exp_anchor 'max'. Expected values below come from that rule,
computed here independently of the lib."""
import json
import os
import sys
import tempfile

import pytest
import torch
import torch.nn as nn

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, "/Users/avrahamraviv/PycharmProjects")
sys.path.insert(0, "/home/avrahamra/PycharmProjects")

from fixed_point.hw_grids import load_hw_grids
from fixed_point.mx_fixed_point import normalize_xblock_accum
from fixed_point.mx_fixed_point_hw import (block_absmax, block_exp_per_element,
                                           calibrate_hw_grids, clamp_block_exp,
                                           export_hw_grids, reround_low_blocks,
                                           zeroed_filters)
from mx_quantizer import MXQuantizer

O, CIN = 8, 16
# 40x from the first filter to the last (configs/cases.py conv_oc_gain)
GAIN = torch.tensor([1.0, 0.6, 0.35, 0.2, 0.12, 0.07, 0.04, 0.025]).view(-1, 1, 1, 1)


def _conv(gain=GAIN, convT=False):
    g = torch.Generator().manual_seed(5)
    if convT:
        c = nn.ConvTranspose2d(CIN, O, 4, stride=2, padding=1)
        w = torch.randn(CIN, O, 4, 4, generator=g) * 0.1 * gain.view(1, -1, 1, 1)
    else:
        c = nn.Conv2d(CIN, O, 3, padding=1)
        w = torch.randn(O, CIN, 3, 3, generator=g) * 0.1 * gain
    with torch.no_grad():
        c.weight.copy_(w)
        c.bias.copy_(torch.randn(O, generator=g) * 0.05)
    return c


class _Net(nn.Module):
    """`op`: one conv, or a conv + PReLU (PLA folds it into the PCU)."""

    def __init__(self, gain=GAIN, convT=False, prelu=False):
        super().__init__()
        c = _conv(gain, convT)
        if prelu:
            act = nn.PReLU(O)
            with torch.no_grad():
                act.weight.copy_(torch.tensor([0.0, 0.25, 0.1, 1.0, 0.5, 0.05, 0.3, 0.2]))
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
            "in_exp_bits": 4, "in_exp_mode": "infer", "convT": "hw", "verbose": 0, **xb}


def _write_cfg(hw_grids=None, top=None, layers=("op",), groups=None, **xb):
    tmp = tempfile.mkdtemp()
    sp = {"w_elem_format": "int8", "a_elem_format": "int8", "block_size": 32,
          "custom_cuda": False, "xblock_accum": _xb(**xb)}
    cfg = {"mx_specs": sp, "layers": list(layers), "ptq": False, "measure_error": False,
           **(top or {})}
    if groups is not None:
        cfg["groups"] = {k: {**sp, "xblock_accum": _xb(**v)} for k, v in groups.items()}
    if hw_grids is not None:
        cfg["hw_grids"] = hw_grids
    with open(os.path.join(tmp, "mx_config.json"), "w") as f:
        json.dump(cfg, f)
    return tmp


def _model(net=None, calibrate=True, layers=("op",), **xb):
    model = MXQuantizer(save_dir=_write_cfg(layers=layers, **xb)).quant(net or _Net())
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


def _sqnr(ref, y):
    ref, y = ref.double(), y.double()
    return float(10 * torch.log10((ref ** 2).sum() / ((ref - y) ** 2).sum()))


def _top_exp(q):
    amax = block_absmax(q, 32, "flatten")
    return int(torch.frexp(amax.max())[1]) - 1


def _assert_two_codes(c):
    """Every weight on the code-0 step 2^(base - 6), the top block at code
    1, some block below the base (so the register really cut)."""
    base, q = c.weight_exp_base(), c._last_qw
    step = 2.0 ** (base - 6)
    assert torch.equal(q, torch.round(q / step) * step)
    assert _top_exp(q) == base + 1
    assert bool((block_absmax(q, 32, "flatten") < 2.0 ** base).any())


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_default_is_unset():
    assert normalize_xblock_accum({})["w_exp_bits"] is None
    assert normalize_xblock_accum({"in_exp_bits": 4, "in_exp_mode": "infer",
                                   "w_exp_bits": 1})["w_exp_bits"] == 1


@pytest.mark.parametrize("bad,why", [
    ({"w_exp_bits": 0, "in_exp_bits": 4, "in_exp_mode": "infer"}, "w_exp_bits must"),
    ({"w_exp_bits": 9, "in_exp_bits": 8, "in_exp_mode": "infer"}, "w_exp_bits must"),
    ({"w_exp_bits": True, "in_exp_bits": 4, "in_exp_mode": "infer"}, "w_exp_bits must"),
    ({"w_exp_bits": 1}, "needs the register on"),
    ({"w_exp_bits": 1, "in_exp_bits": 4}, "needs the register on"),
    ({"w_exp_bits": 5, "in_exp_bits": 4, "in_exp_mode": "infer"}, "> in_exp_bits"),
])
def test_config_refusals(bad, why):
    with pytest.raises(ValueError, match=why):
        normalize_xblock_accum(bad)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def test_reround_low_blocks_rounds_once():
    """A block one code below the base: microxcaling rounds 1.3 to 1.5 on its
    own step 0.5, and re-rounding that to the base step 1 goes to 2 (two
    roundings); rounded once from the float it is 1. Truncate: the same."""
    x = torch.zeros(1, 64)
    x[0, :32] = 100.0                    # block exp 6: base 6, step 2^0
    x[0, 32] = 40.0                      # block exp 5: one below the base
    x[0, 33] = 1.3
    q = x.clone()
    q[0, 33] = 1.5                       # what microxcaling's nearest gave
    twice, _ = clamp_block_exp(q, 6, 1)
    once = reround_low_blocks(q, x, 6, 32, "xblock")
    assert float(twice[0, 33]) == 2.0 and float(once[0, 33]) == 1.0
    assert torch.equal(once[0, :33], q[0, :33])       # 40 is on the base step
    qt = x.clone()
    qt[0, 33] = 1.0
    assert torch.equal(reround_low_blocks(qt, x, 6, 32, "xblock", round="truncate"),
                       clamp_block_exp(qt, 6, 1, round="truncate")[0])


@pytest.mark.parametrize("blockify", ["channel", "xblock", "flatten"])
def test_block_exp_per_element_in_every_layout(blockify):
    """Each element gets floor(log2 max|block|) of its own block, computed
    here block by block; an all-zero block gives -inf."""
    g = torch.Generator().manual_seed(3)
    q = torch.randn(3, 40, 2, 37, generator=g) * torch.exp2(torch.randint(-8, 8, (3, 40, 2, 37),
                                                                          generator=g).float())
    q[1] = 0
    got = block_exp_per_element(q, 32, blockify)
    if blockify == "channel":
        v = q.movedim(1, -1)
    elif blockify == "xblock":
        v = q
    else:
        v = q.reshape(3, -1)
    want = torch.empty(v.shape)
    flat_v, flat_w = v.reshape(-1, v.shape[-1]), want.view(-1, v.shape[-1])
    for r in range(flat_v.shape[0]):
        for b0 in range(0, v.shape[-1], 32):
            m = float(flat_v[r, b0:b0 + 32].abs().max())
            flat_w[r, b0:b0 + 32] = float("-inf") if m == 0 else torch.frexp(
                torch.tensor(m))[1].item() - 1
    if blockify == "channel":
        want = want.movedim(-1, 1)
    want = want.reshape(q.shape)
    assert torch.equal(got, want)


def test_zeroed_filters_counts_only_real_filters():
    w = torch.ones(3, 2)
    w[2] = 0
    q = w.clone()
    q[1] = 0
    assert zeroed_filters(w, q) == 1


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

def test_se1_weights_two_codes_activations_keep_e4():
    model = _model(w_exp_bits=1)
    _run(model, _data(1, seed=9)[0])
    c = _hw(model)
    _assert_two_codes(c)
    amax = block_absmax(c._last_qi, 32, "xblock")
    e = torch.frexp(amax[amax > 0])[1] - 1
    assert int(e.max() - e.min()) > 1                  # more than 2 codes


@pytest.mark.parametrize("mant_round", ["nearest", "truncate"])
def test_se1_weights_round_once_from_the_float(mant_round):
    """Blocks below the base: round(w / step) * step of the float weight (one
    rounding: half away for nearest, toward zero for truncate)."""
    model = _model(w_exp_bits=1, mant_round=mant_round)
    _run(model, _data(1, seed=9)[0])
    c = _hw(model)
    step = 2.0 ** (c.weight_exp_base() - 6)
    w, q = c.weight.detach().reshape(O, -1), c._last_qw.reshape(O, -1)
    low = (block_absmax(c._last_qw, 32, "flatten") < 2.0 ** c.weight_exp_base())
    sel = low.repeat_interleave(32, 1)[:, :w.shape[1]]
    v = w.abs() / step
    once = (torch.trunc(v) if mant_round == "truncate" else torch.floor(v + 0.5))
    once = once.copysign(w) * step
    assert bool(sel.any())
    assert torch.equal(q[sel], once[sel])


def test_se1_costs_on_spread_filters_vs_e4():
    """Measured, not a bound: SE=1 loses on the small filters of a 40x
    spread; e4 keeps each filter's own exponent."""
    x = _data(1, seed=9)[0]
    ref = _Net()(x).detach()
    se1 = _sqnr(ref, _run(_model(w_exp_bits=1), x))
    e4 = _sqnr(ref, _run(_model(), x))
    assert e4 > se1 > 20


def test_w_exp_bits_equal_to_in_exp_bits_only_rounds_once():
    """w_exp_bits 4 = the activations' width: same register as unset, the
    weights only round once (equal to unset wherever no block is cut)."""
    x = _data(1, seed=9)[0]
    a, b = _model(), _model(w_exp_bits=4)
    _run(a, x), _run(b, x)
    assert _hw(a).weight_exp_base() == _hw(b).weight_exp_base()
    qa, qb = _hw(a)._last_qw, _hw(b)._last_qw
    keep = block_absmax(qa, 32, "flatten") >= 2.0 ** _hw(a).weight_exp_base()
    sel = keep.repeat_interleave(32, 1)[:, :CIN * 9].reshape(qa.shape)
    assert torch.equal(qa[sel], qb[sel])


def test_dead_filter_zeroed_counted_and_logged(capsys):
    """A filter 2^-12 below the layer max: SE=1 zeroes it. Counted, logged
    once, the channel outputs its bias only, nothing is NaN."""
    gain = GAIN.clone()
    gain[3] = 2.0 ** -12
    model = _model(_Net(gain), w_exp_bits=1, verbose=1)
    capsys.readouterr()
    x = _data(1, seed=9)[0]
    y = _run(model, x)
    _run(model, x)
    c = _hw(model)
    assert torch.isfinite(y).all() and c.w_zeroed == 1
    assert capsys.readouterr().out.count("1/8 filters quantize to all zero") == 1
    b = float(c.bias[3])
    assert torch.allclose(y[:, 3], torch.full_like(y[:, 3], b), atol=2.0 ** int(c.e_qa_out))


@pytest.mark.parametrize("overflow", ["clamp", "raise"])
def test_min_anchor_raises_naming_max(overflow):
    with pytest.raises(ValueError, match="in_exp_anchor 'max'"):
        _model(w_exp_bits=1, in_exp_anchor="min", overflow=overflow)
    model = _model(calibrate=False, w_exp_bits=1, in_exp_anchor="min", overflow=overflow,
                   hw_grids={"op": {"e_layer_min": -30, "e_qa_out": -20, "e_base_a": -14}})
    with pytest.raises(RuntimeError, match="in_exp_anchor 'max'"):
        _run(model, _data(1)[0])


@pytest.mark.parametrize("overflow", ["clamp", "raise"])
def test_weight_above_a_stale_base_raises(overflow):
    """A config e_base_w below the weights' top block: the top would saturate
    silently; with w_exp_bits it raises in eval in both overflow modes."""
    grids = {"op": {"e_layer_min": -30, "e_qa_out": -20, "e_base_a": -14, "e_base_w": -12}}
    model = _model(calibrate=False, w_exp_bits=1, overflow=overflow, hw_grids=grids)
    with pytest.raises(RuntimeError, match="weight: block exponents"):
        _run(model, _data(1)[0])
    model.train()                                       # train: graceful clamp
    model(_data(1)[0])


def test_grids_round_trip():
    tmp = _write_cfg(w_exp_bits=1, top={"calibrate_hw_grids": {"batches": 4, "verbose": 0}})
    model = MXQuantizer(save_dir=tmp).quant(_Net(), data=_data())
    path = os.path.join(tmp, "mx_config_grids.json")
    entry = load_hw_grids(path)["op"]
    w_top = _top_exp(model.op.weight.detach())
    assert entry["e_base_w"] == w_top - 1               # 2 codes, top at code 1
    # accumulator floor: no product below the two register bases
    assert entry["e_layer_min"] >= entry["e_base_a"] + entry["e_base_w"] - 12
    x = _data(1, seed=9)[0]
    y = _run(model, x)
    model2 = MXQuantizer(save_dir=tmp, config_path=path).quant(_Net())
    assert model2.op.e_base_w == entry["e_base_w"]
    assert torch.equal(_run(model2, x), y)


def test_accumulator_floor_uses_the_weight_register():
    """Inputs with rows 2^-40 below the rest: their products sit far below
    the registers, so e_layer_min is the floor e_base_a + e_base_w - 12, with
    the SE=1 weight base (top - 1), not the e4 one (top - 15)."""
    data = _data()
    for x in data:
        x[..., :2, :] *= 2.0 ** -40
    model = MXQuantizer(save_dir=_write_cfg(w_exp_bits=1)).quant(_Net())
    calibrate_hw_grids(model, data, num_batches=4, verbose=0)
    g = export_hw_grids(model)["op"]
    assert g["e_base_w"] == _top_exp(model.op.weight.detach()) - 1
    assert g["e_layer_min"] == g["e_base_a"] + g["e_base_w"] - 12


# ---------------------------------------------------------------------------
# With the other HW switches
# ---------------------------------------------------------------------------

def test_with_pla_bins():
    """PLA on (pla 'infer', pla_bias 'bins'): the PReLU folds into the PCU
    and the conv still runs SE=1 weights; grids round trip."""
    tmp = _write_cfg(layers=("op.0",), w_exp_bits=1, pla="infer", pla_bias="bins",
                     top={"calibrate_hw_grids": {"batches": 4, "verbose": 0}})
    model = MXQuantizer(save_dir=tmp).quant(_Net(prelu=True), data=_data())
    x = _data(1, seed=9)[0]
    y = _run(model, x)
    c = _hw(model)
    assert c._pla_last
    _assert_two_codes(c)
    path = os.path.join(tmp, "mx_config_grids.json")
    entry = load_hw_grids(path)["op.0"]
    assert "pla_bin_scales" in entry and entry["e_base_w"] == c.weight_exp_base()
    model2 = MXQuantizer(save_dir=tmp, config_path=path).quant(_Net(prelu=True))
    assert torch.equal(_run(model2, x), y)
    ref = _Net(prelu=True)(x).detach()
    assert _sqnr(ref, y) > 20


def test_with_input_layer_group():
    """The input_layer group (in_mode 'int', in_int_scale 'free'): the input
    scale folds into the weights, the SE=1 register is of w * in_scale."""
    tmp = _write_cfg(groups={"input_layer": {"in_mode": "int", "in_int_scale": "free",
                                             "w_exp_bits": 1}},
                     layers=({"name": "op", "group": "input_layer"},),
                     top={"calibrate_hw_grids": {"batches": 4, "verbose": 0}})
    model = MXQuantizer(save_dir=tmp).quant(_Net(), data=_data())
    c = model.op
    s = float(c.in_scale)
    assert s != 2.0 ** round(torch.log2(torch.tensor(s)).item())    # free, not POT
    x = _data(1, seed=9)[0]
    y = _run(model, x)
    _assert_two_codes(c)
    assert c.weight_exp_base() == _top_exp(c.weight.detach() * s) - 1
    path = os.path.join(tmp, "mx_config_grids.json")
    model2 = MXQuantizer(save_dir=tmp, config_path=path).quant(_Net())
    assert torch.equal(_run(model2, x), y)


def test_with_convT_hw():
    """convT 'hw': MXConvTranspose2dHW is the HW conv on its equivalent conv
    weight, so the SE=1 register holds that weight."""
    model = _model(_Net(convT=True), w_exp_bits=1)
    c = model.op
    assert type(c).__name__ == "MXConvTranspose2dHW"
    x = _data(1, seed=9)[0]
    y = _run(model, x)
    _assert_two_codes(c)
    assert _sqnr(_Net(convT=True)(x).detach(), y) > 20


def test_with_static_shift_bits():
    """static_shift_bits 7: the grids carry static_shift = -(e_qa_out + 12)
    and the layer runs."""
    tmp = _write_cfg(w_exp_bits=1, static_shift_bits=7,
                     top={"calibrate_hw_grids": {"batches": 4, "verbose": 0}})
    model = MXQuantizer(save_dir=tmp).quant(_Net(), data=_data())
    entry = load_hw_grids(os.path.join(tmp, "mx_config_grids.json"))["op"]
    assert entry["static_shift"] == -(entry["e_qa_out"] + 12)
    _run(model, _data(1, seed=9)[0])
    _assert_two_codes(model.op)
    assert export_hw_grids(model)["op"]["static_shift"] == entry["static_shift"]


@pytest.mark.parametrize("net,why", [
    (nn.Sequential(nn.Conv2d(CIN, CIN, 3, groups=CIN)), "groups=16"),
    (nn.Sequential(nn.ConvTranspose2d(CIN, O, 2, stride=2, groups=2)), "convT, groups=2"),
    (nn.Sequential(nn.Linear(32, 8)), "linear"),
])
def test_layers_off_the_hw_path_refused(net, why):
    with pytest.raises(ValueError, match=why):
        MXQuantizer(save_dir=_write_cfg(layers=("0",), w_exp_bits=1)).quant(net)
