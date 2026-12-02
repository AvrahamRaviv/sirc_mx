"""uint8 first-layer input (xblock_accum.in_int_format 'uint8', with in_mode
'int'): codes round(x / s) in [0, 255], s = max|x| / 255. The kernel takes
every code exactly (MXINT8 would drop the LSB of codes > 127) and sums the
products the HW uint8 x int8 multiplier makes. 'int8' (default) unchanged."""
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(__file__))

import test_hw_w_pc as T
from fixed_point.mx_fixed_point import normalize_xblock_accum
from fixed_point.mx_fixed_point_hw import (calibrate_hw_grids, in_int_scale_from_absmax,
                                           int_input)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.op = nn.Conv2d(3, 8, 3, padding=1)
        with torch.no_grad():
            self.op.weight.copy_(torch.randn(8, 3, 3, 3, generator=g) * 0.2)
            self.op.bias.copy_(torch.randn(8, generator=g) * 0.05)

    def forward(self, x):
        return self.op(x)


def _img(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, 8, 40, generator=g)          # an image in [0, 1]


def _model(fmt, **xb):
    m = T._model(net=_Net(), calibrate=False, in_mode="int", in_int_format=fmt,
                 out_window="off", **xb)
    calibrate_hw_grids(m, [_img(i) for i in range(4)], num_batches=4, verbose=0)
    return m


def test_default_is_int8():
    assert normalize_xblock_accum({"enabled": True})["in_int_format"] == "int8"
    with pytest.raises(ValueError, match="in_int_format"):
        normalize_xblock_accum({"enabled": True, "in_int_format": "uint16"})


def test_scale_and_codes():
    assert in_int_scale_from_absmax(2.55, "free", 255) == pytest.approx(0.01)
    assert in_int_scale_from_absmax(2.55, "pot", 255) == 2.0 ** -6   # 2.55/2^-6 = 163
    x = torch.tensor([-0.3, 0.0, 1.27, 1.28, 2.53, 2.55, 3.0])
    q = int_input(x, 0.01, lo=0, hi=255)
    assert q.tolist() == [0, 0, 127, 128, 253, 255, 255]
    with pytest.raises(RuntimeError, match="outside uint8"):
        int_input(x, 0.01, check=True, lo=0, hi=255)


@pytest.mark.parametrize("fmt,top", [("int8", 127), ("uint8", 255)])
def test_calibrated_scale(fmt, top):
    m = T._hw(_model(fmt))
    absmax = max(float(_img(i).abs().max()) for i in range(4))
    assert m.in_scale == pytest.approx(absmax / top)


@pytest.mark.parametrize("backend", ["python",
                                     pytest.param("triton", marks=pytest.mark.skipif(
                                         not torch.cuda.is_available(), reason="cuda"))])
def test_uint8_kernel_exact(backend):
    """Every code 0..255 reaches the kernel; the output is the exact integer
    sum of code x weight products, plus the bias, on the accumulator grid."""
    model = _model("uint8", backend=backend)
    m = T._hw(model)
    x = _img(11)
    x[0, 0, 0, :6] = torch.tensor([253, 255, 129, 131, 127, 1]) * m.in_scale  # odd codes > 127
    dev = "cuda" if backend == "triton" else "cpu"
    model.to(dev)
    out = T._run(model, x.to(dev)).double().cpu()
    q = m._last_qi.double().cpu()
    assert torch.equal(q, torch.round(x.double() / m.in_scale).clamp(0, 255))
    assert q[0, 0, 0, :6].tolist() == [253, 255, 129, 131, 127, 1]
    assert int(q.max()) > 127
    lsb = 2.0 ** int(m.e_layer_min)
    b = torch.round(m.bias.detach().double().cpu() / lsb) * lsb
    ref = F.conv2d(q, m._last_qw.double().cpu(), b, padding=1)
    assert torch.equal(out, ref)
    assert int(m._sat_seen_life) == 0


def test_uint8_beats_int8_on_images():
    """One more bit of input resolution: against the same quantized weights
    on the unquantized input, the error halves on [0, 1] images."""
    errs = {}
    for fmt in ("int8", "uint8"):
        model = _model(fmt)
        m = T._hw(model)
        x = _img(21)
        out = T._run(model, x).double()
        ref = F.conv2d(x.double() / m.in_scale, m._last_qw.double(),
                       m.bias.detach().double(), padding=1)
        errs[fmt] = float((out - ref).abs().mean())
    assert errs["uint8"] < 0.6 * errs["int8"], errs
