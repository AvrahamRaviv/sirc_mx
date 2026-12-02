"""configs/infer_dof/: one config per DOF inference experiment, each made to
generate its static HW grids offline (quant() with calibrate_hw_grids, which
writes <save_dir>/mx_config_grids.json).

Each config is checked as the owner runs it, on a CPU stand-in of the DOF net
that has the same layer names and kinds (HW convs, dense ConvTranspose2d,
grouped ConvTranspose2d, the shared warp called at two pyramid levels):
  * it is the named change from its parent config, and nothing else;
  * quant() with data writes mx_config_grids.json holding a grid for every
    layer of every kind the experiment puts on the HW path, the warp's static
    scales when the warp is on, and the shared-exponent bases with se4;
    with the HW switches (se4_warp_convT_hw), also the PLA fold, the static
    shift, the first layer's int input scale, the warp output scale per call
    site and the model output on the Q8.8 grid;
  * that grids file then loads and runs with no data (inference never
    calibrates).
The expected layers per config are declared here from configs/infer_dof/
README.md, never read back from what the library wrote.
"""

import copy
import glob
import json
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "configs"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, "/Users/avrahamraviv/PycharmProjects")
sys.path.insert(0, "/home/avrahamra/PycharmProjects")

from cases import Warp                    # noqa: E402  the float warp spec
from mx_layers_act import MXActQuant      # noqa: E402
from mx_layers_blocked import MXConv2dHW  # noqa: E402
from fixed_point.mx_fixed_point import _get_xblock_cfg  # noqa: E402
from mx_layers_convT import MXConvTranspose2dHW  # noqa: E402
from mx_quantizer import MXQuantizer      # noqa: E402
from mx_quantizer import MXConvTranspose2d  # noqa: E402  plain MX convT

DIR = os.path.join(_ROOT, "configs", "infer_dof")
CH = 32                                   # one NPE block of channels

# DOF layer names, as the configs list them.
CONVS = ([f"model.block{b}.conv0.{i}.0" for b in (2, 3, 4) for i in (0, 1)]
         + [f"model.block{b}.convblock.{i}.0" for b in (2, 3, 4) for i in range(6)]
         + [f"model.feature_pyramid_extractor.convs.{i}.{j}.0"
            for i in range(3) for j in (0, 1)])
CONVT_HW = [f"model.block{b}.conv1" for b in (2, 3, 4)]               # dense
CONVT_PLAIN = [f"model.block{b}.convtranspose_2" for b in (2, 3)]     # grouped
WARP = "model.warp"
WARP_SITES = 2
# The warp operands as arch set them (2026-10-08): ref plain int8 with a
# calibrated static scale, grid Q8.8 signed 16-bit.
WARP_REF = {"total_bits": 8, "signed": True, "calibrate": True,
            "round": "half_away", "saturate": True}
WARP_GRID = {"total_bits": 16, "frac_bits": 8, "signed": True,
             "round": "half_away", "saturate": True}
# Where the README says the warp and convT entries come from.
SOURCE = os.path.join(_ROOT, "configs", "mx_config_dof_run_win_cal_convT.json")
# Where the README says the HW switches come from: the lib's HW-exact DOF run
# config, and the warp output from the NPE sim config.
HW_SOURCE = os.path.join(_ROOT, "configs", "mx_config_dof_run_hw_exact.json")
NPE_SOURCE = os.path.join(_ROOT, "configs", "mx_config_npe_e4.json")
HW_XBLOCK = ["pla", "pla_bias", "bias_round", "out_round", "out_margin_bits",
             "in_exp_anchor", "static_shift_bits"]
# Owner 2026-11-17 ("Add the ties-up rounding"): in the HW config the warp
# reference, the warp output and the model out_quant round half up, ties
# toward +inf, the NPE PCU rule (warp Q&A Q7); co-manager 2026-11-17: the warp
# grid too (Q5: the producing PCU rounds it, ties up). Every other config keeps
# the lib default.
HW_ROUND = "half_up"
FIRST = "model.feature_pyramid_extractor.convs.0.0.0"   # group input_layer
PLA_FOLDED = CONVS    # each directly followed by its activation in a Sequential
PLA_KEYS = ["pla_frac", "pla_m_pos", "pla_m_neg",
            "pla_bin_bounds", "pla_bin_scales", "pla_bin_biases"]
OUT_FRAC = 8          # model output Q8.8

# Config -> (parent, convT on, warp on, 4-bit SE register on, HW switches on):
# README.md.
EXPECTED = {
    "base":              (None,  False, False, False, False),
    "se4":               ("base", False, False, True,  False),
    "se4_warp":          ("se4",  False, True,  True,  False),
    "se4_convT":         ("se4",  True,  False, True,  False),
    "se4_warp_convT":    ("se4",  True,  True,  True,  False),
    "se4_warp_convT_hw": ("se4_warp_convT", True, True, True, True),
    "se4_warp_convT_hw_se1w": ("se4_warp_convT_hw", True, True, True, True),
    "se4_warp_convT_hw_wpc": ("se4_warp_convT_hw", True, True, True, True),
    "se4_warp_convT_hw_wpc_dw": ("se4_warp_convT_hw_wpc", True, True, True, True),
    "se4_warp_convT_hw_wpc_dw_a4": ("se4_warp_convT_hw_wpc_dw", True, True, True, True),
    "se4_warp_convT_hw_wpc_dw_a4conv": ("se4_warp_convT_hw_wpc_dw", True, True, True, True),
    "se4_warp_convT_hw_wpc_dw_a4one": ("se4_warp_convT_hw_wpc_dw", True, True, True, True),
}
# SE=1 weights (owner 2026-11-25, README.md): the parent plus w_exp_bits 1 and
# in_exp_anchor 'max' in the global block and the input_layer group.
SE1W = {"se4_warp_convT_hw_se1w"}
SE1W_BLOCKS = (("mx_specs",), ("groups", "input_layer"))


# Per-channel int8 weights (owner 2026-11-30, README.md): the parent plus
# w_quant 'int_pc' (free scale, max calib) and in_exp_anchor 'max' in the
# global block and the input_layer group.
WPC = {"se4_warp_convT_hw_wpc", "se4_warp_convT_hw_wpc_dw", "se4_warp_convT_hw_wpc_dw_a4",
       "se4_warp_convT_hw_wpc_dw_a4conv", "se4_warp_convT_hw_wpc_dw_a4one"}
WPC_KEYS = {"w_quant": "int_pc", "w_pc_scale": "free", "w_pc_calib": "max"}
W_PC_GRID = ["w_pc_frac", "w_pc_mult", "w_pc_exp"]

# Owner 2026-11-30 (README.md): the parent plus acc_headroom_bits 8 in the
# input_layer group and the grouped convT on the HW path (no convT_plain).
DW = {"se4_warp_convT_hw_wpc_dw", "se4_warp_convT_hw_wpc_dw_a4",
      "se4_warp_convT_hw_wpc_dw_a4conv", "se4_warp_convT_hw_wpc_dw_a4one"}

# Owner 2026-12-01 (README.md): the parent with int4 activations (mixed
# precision, weights stay int8 int_pc) in the global block; the input_layer
# group keeps its int8 image input.
A4 = {"se4_warp_convT_hw_wpc_dw_a4"}


# Owner 2026-12-01: the parent with the regular convs (CONVS but the
# input_layer one) in a group `conv_a4` = the global block with int4 acts;
# convT (dense and grouped) and the input layer stay int8.
A4CONV = {"se4_warp_convT_hw_wpc_dw_a4conv": sorted(
    n for n in CONVS if n != "model.feature_pyramid_extractor.convs.0.0.0"),
    # one conv at int4 acts, all else as the parent (per-layer sensitivity)
    "se4_warp_convT_hw_wpc_dw_a4one": ["model.block2.convblock.2.0"]}


def _without_a4conv(cfg, want):
    c = copy.deepcopy(cfg)
    g = c["groups"].pop("conv_a4")
    assert g["a_elem_format"] == "int4"
    g["a_elem_format"] = "int8"
    assert g == c["mx_specs"]
    names = [l["name"] for l in c["layers"] if isinstance(l, dict) and l.get("group") == "conv_a4"]
    assert sorted(names) == want
    c["layers"] = [l["name"] if isinstance(l, dict) and l.get("group") == "conv_a4" else l
                   for l in c["layers"]]
    return c


def _without_a4(cfg):
    c = copy.deepcopy(cfg)
    assert c["mx_specs"]["a_elem_format"] == "int4"
    assert c["groups"]["input_layer"]["a_elem_format"] == "int8"
    c["mx_specs"]["a_elem_format"] = "int8"
    return c


# Owner 2026-12-01: w_pc_exp_span 8 (dead filters) in se4_warp_convT_hw_wpc_dw
# only, global block and input_layer group; its int4 children predate it.
SPAN_BLOCKS = (("mx_specs",), ("groups", "input_layer"))


def _strip_span(cfg):
    c = copy.deepcopy(cfg)
    for path in SPAN_BLOCKS:
        d = c
        for k in path:
            d = d[k]
        assert d["xblock_accum"].pop("w_pc_exp_span") == 8
    return c


def _without_dw(cfg, par):
    """`cfg` with the dw change taken out: headroom back, convT_plain back."""
    c = _strip_span(cfg)
    xb = c["groups"]["input_layer"]["xblock_accum"]
    assert xb["acc_headroom_bits"] == 8
    xb["acc_headroom_bits"] = par["groups"]["input_layer"]["xblock_accum"]["acc_headroom_bits"]
    assert "convT_plain" not in c["groups"]
    c["groups"]["convT_plain"] = par["groups"]["convT_plain"]
    c["layers"] = [{"name": l, "group": "convT_plain"} if l in CONVT_PLAIN else l
                   for l in c["layers"]]
    return c


def _without_wpc(cfg):
    """`cfg` with the per-channel weight change taken out (anchor back to 'min')
    and the uint8 image input with it (HW guideline 2026-12-02)."""
    c = copy.deepcopy(cfg)
    assert c["groups"]["input_layer"]["xblock_accum"].pop("in_int_format") == "uint8"
    for path in SE1W_BLOCKS:
        d = c
        for k in path:
            d = d[k]
        xb = d["xblock_accum"]
        assert {k: xb.pop(k) for k in WPC_KEYS} == WPC_KEYS
        assert xb["in_exp_anchor"] == "max"
        xb["in_exp_anchor"] = "min"
    return c


def _without_se1w(cfg):
    """`cfg` with the SE=1 weight change taken out (anchor back to 'min')."""
    c = copy.deepcopy(cfg)
    for path in SE1W_BLOCKS:
        d = c
        for k in path:
            d = d[k]
        xb = d["xblock_accum"]
        assert (xb.pop("w_exp_bits"), xb["in_exp_anchor"]) == (1, "max")
        xb["in_exp_anchor"] = "min"
    return c


def _load(name):
    with open(os.path.join(DIR, name + ".json")) as f:
        return json.load(f)


def _act(n=CH):
    return nn.Sequential(nn.Conv2d(n, n, 3, padding=1), nn.LeakyReLU(0.1))


class _Block(nn.Module):
    """conv0 (2) + convblock (6) on the HW path, a dense convT (conv1), and
    for block2/3 a grouped convT (convtranspose_2): DOF's names and kinds."""

    def __init__(self, grouped_convT):
        super().__init__()
        self.conv0 = nn.Sequential(_act(), _act())
        self.convblock = nn.Sequential(*[_act() for _ in range(6)])
        self.conv1 = nn.ConvTranspose2d(CH, CH, 4, stride=2, padding=1)
        self.convtranspose_2 = (nn.ConvTranspose2d(CH, CH, 4, stride=2, padding=1,
                                                   groups=CH)
                                if grouped_convT else None)

    def forward(self, x):
        y = self.convblock(self.conv0(x))
        up = self.conv1(y)
        if self.convtranspose_2 is not None:
            up = up + self.convtranspose_2(y)
        return F.avg_pool2d(up, 2)


class _FPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Sequential(_act(), _act()) for _ in range(3)])

    def forward(self, x):
        for c in self.convs:
            x = c(x)
        return x


class _DOF(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_pyramid_extractor = _FPN()
        self.warp = Warp()
        self.block2 = _Block(True)
        self.block3 = _Block(True)
        self.block4 = _Block(False)

    def forward(self, x, flow):
        f = self.warp(self.feature_pyramid_extractor(x), flow)   # call site 0
        f = self.block2(f)
        f = self.warp(f, flow)                                   # call site 1
        return self.block4(self.block3(f))


class _Wrapper(nn.Module):
    """The trainer's wrapper: DOF layer names start with "model."."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = _DOF()

    def forward(self, x, flow):
        return self.model(x, flow)


def _fwd(m, b):
    return m(b[0], b[1])


def _data(n=2):
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(1, CH, 8, 8, generator=g),
             torch.randn(1, 2, 8, 8, generator=g)) for _ in range(n)]


def _cpu(cfg):
    """The configs are the owner's GPU run configs. With no CUDA, custom_cuda
    goes off (the sim does the same); triton falls back to python on CPU."""
    cfg = copy.deepcopy(cfg)
    if not torch.cuda.is_available():
        cfg["mx_specs"]["custom_cuda"] = False
        for g in cfg.get("groups", {}).values():
            g["custom_cuda"] = False
    return cfg


def _quant(cfg, tmp, data):
    with open(os.path.join(tmp, "mx_config.json"), "w") as f:
        json.dump(_cpu(cfg), f)
    return MXQuantizer(tmp).quant(_Wrapper(), data=data, forward_fn=_fwd)


def _names(model, cls):
    return sorted(n for n, m in model.named_modules() if type(m) is cls)


def test_folder_holds_exactly_the_documented_configs():
    found = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(DIR, "*.json")))
    assert found, f"no configs in {DIR}"
    assert found == sorted(EXPECTED)
    with open(os.path.join(DIR, "README.md")) as f:
        readme = f.read()
    for name in found:
        assert f"`{name}.json`" in readme, f"{name}.json is not in README.md"


def _name(entry):
    return entry if isinstance(entry, str) else entry["name"]


def _source_entries(names):
    """The `layers` entries for `names`, as the source config holds them."""
    with open(SOURCE) as f:
        src = json.load(f)
    by_name = {_name(l): l for l in src["layers"]}
    return src, [by_name[n] for n in names]


def _entry(cfg, name):
    return next(l for l in cfg["layers"] if _name(l) == name)


def _out_quant_entries(cfg):
    return [l for l in cfg["layers"]
            if isinstance(l, dict) and l.get("kind") == "out_quant"]


def _without_hw(cfg):
    """`cfg` with the HW switches taken out: their xblock keys, the
    input_layer group (the first layer back to a plain name), the warp output,
    the warp reference's and grid's HW rounding (back to their source's) and
    the model out_quant entry."""
    c = copy.deepcopy(cfg)
    for k in HW_XBLOCK:
        del c["mx_specs"]["xblock_accum"][k]
    del c["groups"]["input_layer"]
    layers = []
    for l in c["layers"]:
        if _name(l) == FIRST:
            l = FIRST
        elif _name(l) == WARP:
            del l["output"]
            l["inputs"][0]["fxp"]["round"] = WARP_REF["round"]
            l["inputs"][1]["fxp"]["round"] = WARP_GRID["round"]
        elif l in _out_quant_entries(c):
            continue
        layers.append(l)
    c["layers"] = layers
    return c


def _check_hw_keys_from_their_sources(cfg):
    """Each HW switch added holds the value of the config it is taken from."""
    with open(HW_SOURCE) as f:
        hw = json.load(f)
    with open(NPE_SOURCE) as f:
        npe = json.load(f)
    xb, hxb = cfg["mx_specs"]["xblock_accum"], hw["mx_specs"]["xblock_accum"]
    assert {k: xb[k] for k in HW_XBLOCK} == {k: hxb[k] for k in HW_XBLOCK}
    # Owner 2026-11-12: nearest mantissa (HW agreed), overflow left open (clamp).
    for k in ("mant_round", "overflow", "overflow_saturate"):
        assert k not in xb, f"{k}: must stay the lib default"
    # input_layer = this config's global specs + hw_exact's int input keys.
    want = {k: v for k, v in cfg["mx_specs"].items() if k != "xblock_accum"}
    hin = hw["groups"]["input_layer"]["xblock_accum"]
    want["xblock_accum"] = dict(xb, in_mode=hin["in_mode"],
                                in_int_scale=hin["in_int_scale"])
    assert want["xblock_accum"]["in_mode"] == "int"
    assert cfg["groups"]["input_layer"] == want
    assert _entry(cfg, FIRST) == _entry(hw, FIRST)
    w = _entry(cfg, WARP)
    assert [f["fxp"]["round"] for f in (*w["inputs"], w["output"])] == [HW_ROUND] * 3
    npe_out = _entry(npe, WARP)["output"]
    assert w["output"] == dict(npe_out, fxp=dict(npe_out["fxp"], round=HW_ROUND))
    assert _out_quant_entries(cfg) == [dict(e, round=HW_ROUND) for e in _out_quant_entries(hw)]
    assert _out_quant_entries(cfg)[0]["frac_bits"] == OUT_FRAC


def _without(cfg, layers=(), xblock=(), top=()):
    c = copy.deepcopy(cfg)
    c["layers"] = [l for l in c["layers"]
                   if _name(l) not in layers]
    for k in xblock:
        del c["mx_specs"]["xblock_accum"][k]
    for k in top:
        del c[k]
    return c


@pytest.mark.parametrize("name", [n for n, e in EXPECTED.items() if e[0]])
def test_config_is_its_parent_plus_the_named_change(name):
    """Remove the named change and the parent is what is left, key for key."""
    parent, convT, warp, se4, hw = EXPECTED[name]
    cfg, par = _load(name), _load(parent)
    p_convT, p_warp, p_se4, p_hw = EXPECTED[parent][1:]
    if name in A4:
        assert _without_a4(cfg) == _strip_span(par)
        return
    if name in A4CONV:
        assert _without_a4conv(cfg, A4CONV[name]) == _strip_span(par)
        return
    if name in DW:
        assert _without_dw(cfg, par) == par
        return
    if name in SE1W:
        assert "w_exp_bits" not in json.dumps(par)
        assert "w_exp_bits" not in json.dumps(cfg["groups"]["convT_plain"])
        cfg = _without_se1w(cfg)
    if name in WPC:
        assert "w_quant" not in json.dumps(par)
        assert "w_quant" not in json.dumps(cfg["groups"]["convT_plain"])
        cfg = _without_wpc(cfg)
    if hw and not p_hw:
        _check_hw_keys_from_their_sources(cfg)
        cfg = _without_hw(cfg)
    xb = cfg["mx_specs"]["xblock_accum"]
    rm_layers, rm_xblock, rm_top = [], [], []
    if se4 and not p_se4:
        assert (xb["in_exp_bits"], xb["in_exp_mode"]) == (4, "always")
        rm_xblock += ["in_exp_bits", "in_exp_mode"]
    if convT and not p_convT:
        assert xb["convT"] == "hw"
        rm_layers += CONVT_HW + CONVT_PLAIN
    if warp and not p_warp:
        rm_layers.append(WARP)
        rm_top.append("calibrate_act_scales")
    assert _without(cfg, rm_layers, rm_xblock, rm_top) == par

    # What was added is the source's entries, key for key.
    added = [l for l in cfg["layers"] if _name(l) in rm_layers]
    assert sorted(map(_name, added)) == sorted(rm_layers)
    src, expected = _source_entries(rm_layers)
    for got, want in zip(sorted(added, key=_name), sorted(expected, key=_name)):
        assert got == want, f"{name}: {_name(got)} differs from {SOURCE}"
    if warp and not p_warp:
        assert cfg["calibrate_act_scales"] == src["calibrate_act_scales"]
        entry = next(l for l in added if _name(l) == WARP)
        assert entry["kind"] == "act_quant" and entry["call_sites"] == WARP_SITES
        assert [i["fxp"] for i in entry["inputs"]] == [WARP_REF, WARP_GRID]
        assert "output" not in entry      # README: the warp output stays float


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_quant_writes_grids_for_every_hw_layer_then_infers_from_them(name, tmp_path):
    _, convT, warp, se4, hw = EXPECTED[name]
    tmp = str(tmp_path)
    model = _quant(_load(name), tmp, _data())

    # The stand-in took the paths the experiment asks for.
    hw_convs = _names(model, MXConv2dHW)
    assert hw_convs, "no HW conv in the quantized stand-in"
    dw = name in DW                  # grouped convT on the HW path too
    assert hw_convs == sorted(CONVS)
    assert _names(model, MXConvTranspose2dHW) == (
        sorted(CONVT_HW + (CONVT_PLAIN if dw else [])) if convT else [])
    assert _names(model, MXConvTranspose2d) == (
        sorted(CONVT_PLAIN) if convT and not dw else [])
    assert _names(model, MXActQuant) == ([WARP] if warp else [])
    for n, m in model.named_modules():
        if isinstance(m, MXConv2dHW):          # convT 'hw' included
            want = 1 if name in SE1W else None
            assert _get_xblock_cfg(m).get("w_exp_bits") == want, n

    path = os.path.join(tmp, "mx_config_grids.json")
    assert os.path.exists(path), "quant() wrote no mx_config_grids.json"
    with open(path) as f:
        out = json.load(f)
    grids = out["hw_grids"]
    assert grids, "mx_config_grids.json has an empty hw_grids"

    convT_hw = (CONVT_HW + (CONVT_PLAIN if dw else [])) if convT else []
    kinds = {"conv": CONVS, "convT (HW)": convT_hw}
    for kind, layers in kinds.items():
        missing = [n for n in layers if n not in grids]
        assert not missing, f"{name}: {kind} layers with no grid: {missing}"
    assert sorted(grids) == sorted(CONVS + convT_hw)
    for n, g in grids.items():
        assert isinstance(g["e_layer_min"], int) and isinstance(g["e_qa_out"], int), n
        if name in WPC:                 # int_pc weights: no weight register
            assert "e_base_a" in g and "e_base_w" not in g, f"{name}: {n} {sorted(g)}"
            assert [k for k in W_PC_GRID if k in g] == W_PC_GRID, f"{name}: {n}"
        else:
            has_bases = "e_base_a" in g and "e_base_w" in g
            assert has_bases == se4, f"{name}: {n} shared-exponent bases {g}"
            assert not [k for k in W_PC_GRID if k in g], f"{name}: {n}"
        assert ("static_shift" in g) == hw, f"{name}: {n} static_shift {g}"
        folded = hw and n in PLA_FOLDED
        assert [k for k in PLA_KEYS if k in g] == (PLA_KEYS if folded else []), \
            f"{name}: {n} PLA grid {sorted(g)}"
        if folded and name in WPC:      # composite PCU multiply
            assert g["pla_m_pos"] == g["w_pc_mult"] and g["pla_frac"] == g["w_pc_frac"]
        assert ("in_scale" in g) == (hw and n == FIRST), f"{name}: {n} in_scale"
    if hw:
        assert grids[FIRST]["in_scale"] > 0
    if name in SE1W:
        # 2 weight codes above e_base_w, top at code 1 (max anchor)
        for n, m in model.named_modules():
            if isinstance(m, MXConv2dHW):
                w = (m._hw_weight() * m._in_weight_scale()).detach()
                assert grids[n]["e_base_w"] == int(torch.frexp(w.abs().max())[1]) - 2, n

    entry = [l for l in out["layers"] if isinstance(l, dict) and l["name"] == WARP]
    if warp:
        ref = entry[0]["inputs"][0]["fxp"]
        assert isinstance(ref, list) and len(ref) == WARP_SITES, \
            f"{name}: warp ref scales not written per call site: {ref}"
        assert all(s["scale"] > 0 and "calibrate" not in s for s in ref)
        if hw:
            outs = entry[0]["output"]["fxp"]
            assert isinstance(outs, list) and len(outs) == WARP_SITES, \
                f"{name}: warp output scales not written per call site: {outs}"
            assert all(s["scale"] > 0 and "calibrate" not in s for s in outs)
        else:
            assert "output" not in entry[0]
    else:
        assert not entry

    # Inference: the grids file alone, no data, nothing calibrated.
    infer = os.path.join(tmp, "infer")
    os.makedirs(infer)
    with open(os.path.join(infer, "mx_config.json"), "w") as f:
        json.dump(out, f)
    q = MXQuantizer(infer).quant(_Wrapper())
    assert not os.path.exists(os.path.join(infer, "mx_config_grids.json"))
    q.eval()
    with torch.no_grad():
        y = _fwd(q, _data(1)[0])
    assert torch.isfinite(y).all()
    if hw:
        assert dict(q.named_modules())[FIRST].in_scale == grids[FIRST]["in_scale"]
        steps = y * 2 ** OUT_FRAC
        assert torch.equal(steps, steps.round()), "model output not on Q8.8"
    assert hasattr(q.model, "_mx_out_quant") == hw
