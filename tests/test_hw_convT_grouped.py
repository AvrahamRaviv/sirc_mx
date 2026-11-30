"""Grouped / depthwise ConvTranspose2d on the HW path: a dense conv with a
block-diagonal weight (MXConvTranspose2dHW). Checked against the float
nn.ConvTranspose2d it replaces."""
import os
import sys

import pytest
import torch
import torch.nn as nn

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "/Users/avrahamraviv/PycharmProjects")
sys.path.insert(0, "/home/avrahamra/PycharmProjects")

import test_hw_w_pc as T
from fixed_point.mx_fixed_point_hw import calibrate_hw_grids
from mx_layers_convT import MXConvTranspose2dHW

C = 16


class _Net(nn.Module):
    def __init__(self, groups):
        super().__init__()
        torch.manual_seed(3)
        self.op = nn.ConvTranspose2d(C, C, 4, stride=2, padding=1, groups=groups)

    def forward(self, x):
        return self.op(x)


def _data(n=3):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(1, C, 6, 40, generator=g) for _ in range(n)]


@pytest.mark.parametrize("groups", [C, 4])
@pytest.mark.parametrize("wq", [{}, {"w_quant": "int_pc"}])
def test_grouped_convT_hw(groups, wq):
    net = _Net(groups)
    ref_mod = _Net(groups)
    model = T._model(net=net, calibrate=False, **wq)
    m = model.op
    assert isinstance(m, MXConvTranspose2dHW) and m.conv_groups == groups
    assert m.weight.shape == ref_mod.op.weight.shape
    calibrate_hw_grids(model, _data(), num_batches=3, verbose=0)
    x = _data(1)[0]
    out = T._run(model, x)
    with torch.no_grad():
        ref = ref_mod.op(x)
    assert out.shape == ref.shape
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 0.03, rel
    assert int(m._sat_seen_life) == 0
    # off-diagonal weights are zero: a group sees only its own channels
    dense = m._hw_weight()
    og, ig = C // groups, C // groups
    for g in range(groups):
        blk = dense[g * og:(g + 1) * og].clone()
        blk[:, g * ig:(g + 1) * ig] = 0
        assert blk.abs().sum() == 0
