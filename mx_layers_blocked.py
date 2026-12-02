"""Blocked MX layer variants that expose per-block FP32 partials to the
cross-block accumulator hook.

Only instantiated when `xblock_accum_mode == 'fixed_point'`. With the default
`fp32` mode, `mx_quantizer._replace_layers` keeps the original MXLinear /
MXConv2d, so these classes have zero effect on existing runs.

Scope (Phase A): `MXLinearBlocked` only. Conv2d is Phase B.

Matches `microxcaling.mx.linear.LinearFunction.forward` quantization sequence
(elemwise + MX-quant of operands, elemwise on output and post-bias). Replaces
the flat `F.linear(qis_input, qis_weight)` with a blocked einsum that produces
per-block partials `[..., O, nb]`, then reduces via
`cross_block_accumulate_from_specs(partials, self)`.

Backward: handled by PyTorch autograd through the einsum + reshape + our STE
in the fixed-point accumulator. microxcaling's custom `LinearFunction.backward`
(which re-quantizes grads through MX ops) is NOT reproduced in this first slice.
Documented as a known limitation — Phase C can wrap this in a custom
`torch.autograd.Function`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from microxcaling.mx.linear import Linear as MXLinear
from microxcaling.mx.convolution import Conv2d as MXConv2d
from microxcaling.mx.mx_ops import quantize_mx_op as _quantize_mx_op_raw
from microxcaling.mx.elemwise_ops import quantize_elemwise_op

from fixed_point.mx_fixed_point import (cross_block_accumulate_from_specs, _get_xblock_cfg,
                                        overflow_raises)
from fixed_point.mx_fixed_point_hw import (hw_fxp_conv2d, resolve_out_window_bits,
                                           out_window_sat_word, _apply_out_window,
                                           _bias_to_grid, _sat, signed_range,
                                           clamp_block_exp, floor_log2, in_exp_on,
                                           dilate_input, PLAParams, pla_bins, pla_multipliers,
                                           block_exp_range, check_block_exp,
                                           check_static_shift, int_input, in_int_range, UINT8_IN_FMT,
                                           weight_exp_bits, WEIGHT_ANCHOR_HINT,
                                           reround_low_blocks, zeroed_filters,
                                           w_pc_params, w_pc_quant)
from fixed_point.fxp_quant import _round_to_int

# Activations PLA can fold into the PCU multiply: two segments split at 0.
PLA_ACTS = (nn.PReLU, nn.LeakyReLU, nn.ReLU)


def quantize_mx_op(x, *args, **kwargs):
    """STE wrapper around microxcaling's quantize_mx_op.

    The underlying op does not propagate gradient (Microsoft's MXLinear /
    MXConv2d compensate by wrapping the whole forward in a custom
    autograd.Function with an explicit backward). Our blocked / HW layers
    call quantize_mx_op directly, so without an STE shim the gradient
    chain dies at this op and weight/input grads come out as 0, which
    silently breaks training.

    Forward = the quantized value. Backward = identity (STE).
    """
    with torch.no_grad():
        x_q = _quantize_mx_op_raw(x, *args, **kwargs)
    if not x.requires_grad:
        return x_q
    return x + (x_q - x).detach()


class MXLinearBlocked(MXLinear):
    """MXLinear variant that exposes per-block partials to the cross-block accumulator.

    Requires `in_features % block_size == 0`. Cross-block accumulator config is
    read from attributes on `self` (propagated by `mx_quantizer._replace_layers`):
      - `xblock_accum_mode`       (must be 'fixed_point' to take this path)
      - `xblock_accum_bits`       int in [40, 48]
      - `xblock_accum_saturate`   bool
      - `xblock_accum_ste_mask`   bool
      - `xblock_accum_backend`    'python' | 'triton'
    """

    def forward(self, x):
        if self.mx_none:
            return super().forward(x)
        if self.prequantized_weights:
            assert not self.training, \
                "Cannot use prequantized weights when training!"

        sp = self.mx_specs
        bs = sp['block_size']
        in_feat = x.shape[-1]
        assert in_feat % bs == 0, (
            f"MXLinearBlocked requires in_features ({in_feat}) divisible by "
            f"block_size ({bs})"
        )

        bf_in = quantize_elemwise_op(x, mx_specs=sp, round=sp['round_output'])
        bf_w = quantize_elemwise_op(self.weight, mx_specs=sp, round=sp['round_weight'])
        if self.bias is not None:
            bf_bias = quantize_elemwise_op(self.bias, mx_specs=sp, round=sp['round_weight'])

        qi = quantize_mx_op(
            bf_in, sp,
            elem_format=sp['a_elem_format'],
            axes=[-1],
            round=sp['round_mx_output'],
        )
        qw = quantize_mx_op(
            bf_w, sp,
            elem_format=sp['w_elem_format'],
            axes=[-1],
            round=sp['round_mx_output'],
        )

        if qw.dtype == torch.bfloat16 and qi.dtype != torch.bfloat16:
            qw = qw.to(qi.dtype)

        nb = in_feat // bs
        qi_b = qi.view(*qi.shape[:-1], nb, bs)       # [..., nb, bs]
        qw_b = qw.view(qw.shape[0], nb, bs)          # [O, nb, bs]

        # Per-block partials: same FLOPs as F.linear, just reshaped reduction.
        partials = torch.einsum('...nk,onk->...no', qi_b, qw_b)  # [..., nb, O]
        partials = partials.transpose(-1, -2).contiguous()        # [..., O, nb]

        out = cross_block_accumulate_from_specs(partials, self)   # [..., O]
        out = quantize_elemwise_op(out, mx_specs=sp, round=sp['round_output'])

        if self.bias is not None:
            out = out + bf_bias
            out = quantize_elemwise_op(out, mx_specs=sp, round=sp['round_output'])

        return out


class MXConv2dBlocked(MXConv2d):
    """MXConv2d variant that exposes per-block partials to the cross-block accumulator.

    Requires `in_channels % block_size == 0` and `groups == 1`. Block axis is
    input channels (matches microxcaling's `axes=[1]` scale-sharing).

    Path: quantize operands (elemwise + MX), `F.unfold` the activations to
    `[B, C, kK, L]`, split the C axis into `[nb, bs]` on both operand and
    weight, einsum produces `[B, O, nb, L]` partials, reduce via the
    cross-block accumulator hook, reshape back to `[B, O, H_out, W_out]`.

    Cross-block accumulator config read from `self.xblock_accum_*` attrs
    (propagated by `mx_quantizer._replace_layers`).
    """

    def forward(self, x):
        if self.mx_none:
            return super()._conv_forward(x, self.weight, self.bias)

        assert self.groups == 1, "MXConv2dBlocked: groups != 1 not supported"

        sp = self.mx_specs
        bs = sp['block_size']
        B, C, H, W = x.shape
        assert C % bs == 0, (
            f"MXConv2dBlocked requires in_channels ({C}) divisible by "
            f"block_size ({bs})"
        )

        bf_in = quantize_elemwise_op(x, mx_specs=sp, round=sp['round_output'])
        bf_w = quantize_elemwise_op(self.weight, mx_specs=sp, round=sp['round_weight'])
        if self.bias is not None:
            bf_bias = quantize_elemwise_op(self.bias, mx_specs=sp, round=sp['round_weight'])

        qi = quantize_mx_op(bf_in, sp, elem_format=sp['a_elem_format'], axes=[1])
        qw = quantize_mx_op(bf_w, sp, elem_format=sp['w_elem_format'], axes=[1])

        if qw.dtype == torch.bfloat16 and qi.dtype != torch.bfloat16:
            qw = qw.to(qi.dtype)

        O = qw.shape[0]
        kH, kW = qw.shape[2], qw.shape[3]

        # im2col: [B, C*kH*kW, L]
        x_unf = F.unfold(qi, (kH, kW),
                         dilation=self.dilation,
                         padding=self.padding,
                         stride=self.stride)
        L = x_unf.shape[-1]
        nb = C // bs
        kK = kH * kW

        # F.unfold orders the inner dim as [c * kH*kW + kh*kW + kw], so C is outer.
        x_b = x_unf.view(B, nb, bs, kK, L)    # [B, nb, bs, kK, L]
        w_b = qw.view(O, nb, bs, kK)          # [O, nb, bs, kK]

        # Per-block partials: sum over block-inner (bs) and kernel (kK) dims.
        partials = torch.einsum('bnkpl,onkp->bonl', x_b, w_b)   # [B, O, nb, L]
        partials = partials.permute(0, 1, 3, 2).contiguous()    # [B, O, L, nb]

        out_flat = cross_block_accumulate_from_specs(partials, self)  # [B, O, L]

        sH, sW = self.stride
        pH, pW = self.padding
        dH, dW = self.dilation
        H_out = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
        W_out = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1
        assert H_out * W_out == L

        out = out_flat.view(B, O, H_out, W_out)
        if self.bias is not None:
            out = out + bf_bias.view(1, -1, 1, 1)
        out = quantize_elemwise_op(out, mx_specs=sp, round=sp['round_output'])
        return out


def _pla_bypass(act, args, out):
    """Forward hook on an activation folded into the MXConv2dHW before it:
    the conv's PLA already applied it when its output is marked. A module
    function (not a closure) so it survives deepcopy."""
    x = args[0] if args else None
    return x if getattr(x, "_pla_folded", False) else None


def _reset_hw_call_counts(root, args):
    """Forward pre-hook on the quantized root: a new forward starts, every
    MXConv2dHW in it is uncalled. A module function (not a closure) so the
    hook survives deepcopy / DataParallel replication of the root."""
    for m in root.modules():
        if isinstance(m, MXConv2dHW):
            m._win_calls = 0


def install_hw_call_guard(model):
    """Make an eval-mode forward fail loudly when an MXConv2dHW with the
    output window on is called twice: one hw_grids entry holds one grid, and
    a second call site would silently reuse it. Idempotent. Train mode is not
    checked, so gradient checkpointing (which re-runs forwards) is safe."""
    if getattr(model, "_hw_call_guard", None) is None:
        model._hw_call_guard = model.register_forward_pre_hook(_reset_hw_call_counts)
    return model


class MXConv2dHW(MXConv2d):
    """HW-faithful fixed-point MXConv2d emulation.

    Replaces the FP32 block dot-product with a per-product int8 x int8 multiply,
    signed shift by `Ew + Ea - 2*MANTISSA_BIAS - e_layer_min`, and saturating
    accumulation in a narrow (default 35b) fixed-point accumulator. See
    `mx_fixed_point_hw.hw_fxp_conv2d` for the kernel semantics.

    Requirements:
      - `in_channels % block_size == 0` and `groups == 1` (dispatcher falls back).
      - `e_layer_min` must be populated before inference. Run
        `mx_fixed_point_hw.calibrate_e_layer_min(model, loader)` once, then
        freeze. Alternatively, set via `xblock_accum.e_layer_min` in config.
      - `a_elem_format` / `w_elem_format` must be MXINT (int2..int16; the HW
        pipeline is integer-only). They may differ (mixed precision, e.g.
        int4 acts x int8 weights): products land on 2^(Ea - mb_a + Ew - mb_w).
      - `xblock_accum.out_window` ('off' | 'infer' | 'always') applies the
        static output window at `e_qa_out` ('infer' = eval mode only). Needs
        `e_qa_out`: run `mx_fixed_point_hw.calibrate_hw_grids(model, loader)`.
      - `xblock_accum.in_exp_bits` + `in_exp_mode` model the HW a/w
        shared-exponent register: block exponents limited to
        [e_base, e_base + 2^in_exp_bits - 1] per tensor (see
        `clamp_block_exp`). Input base `e_base_a` is calibrated; weight base
        `e_base_w` comes from the current weights unless the config sets it.
      - `xblock_accum.pla` ('off' | 'infer') folds the activation that follows
        in an nn.Sequential (`fold_pla`) into the PCU multiply before the
        window, in eval mode. The activation module stays in place (state_dict
        unchanged) and passes a PLA output through; train mode runs it as
        before. Multipliers: hw_grids pla_* if set, else from its slope.
      - HW-exact switches, all off by default (`xblock_accum`):
        `mant_round` 'truncate' (a/w mantissas toward zero), `overflow`
        'raise' (eval: accumulator / window / exponent register / int input
        out of range raise instead of clamping; `overflow_saturate`
        ['out_window'] saturates the window to the HW value, +-127 * 2^15 for
        int8/4b, instead), `bias_round` 'half_up',
        `in_exp_anchor` 'min' (register base at the min non-zero block, eval
        only; train stays max-anchored), `w_exp_bits` (the weight register
        width, e.g. SE=1: weights then round once, and a span violation
        raises in eval), `static_shift_bits` (range check of
        the PCU static shift), `in_mode` 'int' (per-tensor int8 input, the
        first layer: q = round(x / in_scale), the scale folded into the
        weights, conv(q, W * s) == conv(q * s, W)).
      - `xblock_accum.w_quant` 'int_pc': per output channel int8 weights
        instead of MX (`w_pc_params`): the kernel gets q * 2^k_o, no weight
        register; a 'free' scale's residual is the PCU multiply (one bin, or
        merged into PLA; window off: a float multiply), hw_grids w_pc_*.
        'free' trains with train_path 'fast' only.
      - `xblock_accum.train_path` 'fast' (default 'hw'): train mode runs a
        float conv on the same MX operands with the kernel's back half as
        fake-quant and its STE backward (`_fast_train_forward`); eval always
        runs the kernel.
    """

    def weight_exp_base(self):
        """Weight SE base: config value, else max block exp of the weights
        minus (2^w_bits - 1), w_bits = `weight_exp_bits` (w_exp_bits, else
        in_exp_bits). None when in_exp_bits is unset."""
        if self.e_base_w is not None:
            return int(self.e_base_w)
        if self._last_e_base_w is not None:
            return int(self._last_e_base_w)
        cfg = _get_xblock_cfg(self)
        bits = weight_exp_bits(cfg)
        # the weight the register sees: in_mode 'int' folds the input scale in
        w = self._hw_weight() * self._in_weight_scale()
        if bits is not None and cfg.get("in_exp_anchor", "max") == "min":
            return block_exp_range(w, self.mx_specs['block_size'],
                                   cfg.get("weight_blockify", "channel"))[0]
        e = floor_log2(float(w.detach().abs().max()))
        return None if bits is None or e is None else e - ((1 << int(bits)) - 1)

    def _in_weight_scale(self):
        """in_mode 'int' folds the input scale into the weights; else 1."""
        if (_get_xblock_cfg(self).get("in_mode", "mx") == "int"
                and self.in_scale is not None):
            return float(self.in_scale)
        return 1.0

    def _mant_round(self):
        """quantize_mx_op round= kwargs for the a/w mantissas: {} keeps the
        microxcaling default (nearest); 'truncate' is its 'floor' (toward zero)."""
        if _get_xblock_cfg(self).get("mant_round", "nearest") == "truncate":
            return {"round": "floor"}
        return {}

    def _hw_weight(self):
        """Weight in conv layout [O, Cin, kH, kW] as the HW path consumes it.
        A subclass whose parameter is stored in another layout (convT)
        returns its re-layout here; the weight quant path is the same."""
        return self.weight

    def _hw_geom(self):
        """Geometry of the conv the kernel runs: stride, padding, dilation,
        plus the input zero-insert (in_dil, in_extra) applied after the
        input is MX-quantized. Plain conv: no zero-insert."""
        return dict(stride=self.stride, padding=self.padding,
                    dilation=self.dilation, in_dil=(1, 1), in_extra=(0, 0))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.e_layer_min = None
        self.e_qa_out = None            # output window grid (calibrate_hw_grids)
        self.e_base_a = None            # input SE base (in_exp_bits; calibrated)
        self.e_base_w = None            # weight SE base; None = from the weights
        self.in_scale = None            # in_mode 'int': input scale (calibrated)
        self.w_zeroed = None            # w_exp_bits: filters quantized to all zero (eval)
        self._w_zeroed_logged = False
        self._last_e_base_w = None
        self._in_exp_cut_life = [0, 0]  # a, w elements changed by the SE register
        # Where each grid came from: 'config' (hw_grids / xblock_accum) or
        # 'calib'. A config value is never replaced unless calibration is forced.
        self._grid_src = {"e_layer_min": None, "e_qa_out": None}
        self._win_calls = None          # set per root forward by install_hw_call_guard
        self.hw_calls = 1               # window calls allowed per forward (hw_grids "calls")
        self._mx_layer_name = None
        self._hw_logged = False
        self._pad_logged = False
        self._fwd_count = 0
        # Lifetime totals (used by report_hw_stats).
        self._sat_total_life = 0
        self._sat_seen_life = 0
        # Sampling-window counters (reset every verbose_sample_every forwards).
        self._sat_total_window = 0
        self._sat_seen_window = 0
        self._win_sat_seen_life = 0     # outputs clipped by the output window
        # Opt-in taps for the single-layer simulator: when set, the forward
        # keeps the MX-quantized operands it fed the accumulator (qi, qw: any
        # backend) and the int64 accumulator word + per-output saturation map
        # (python backend only) of the last call. With the output window on,
        # also the int64 window word O (any backend) + its saturation map.
        self._tap_acc = False
        # track_acc_bits(model): lifetime max |final acc word| and max of the
        # |partial sum| bound, both in accumulator LSBs (None = off).
        self._acc_bits_life = None
        self._last_qi = None
        self._last_qw = None
        self._last_acc = None
        self._last_sat = None
        self._last_win = None
        self._last_win_sat = None
        # PLA: the folded activation, kept in a tuple so it is not registered
        # as a submodule (it stays where it is in the model), and hw_grids
        # multipliers (frac, m_pos, m_neg) when the config gives them.
        self._pla_act = None
        self._pla_grid = None
        self._pla_bins_grid = None      # hw_grids pla_bin_* (bounds, scales, biases)
        self._pla_last = False          # the last forward applied PLA
        # w_quant 'int_pc': hw_grids (frac, mult, exp), else from the weights
        # (cached per weight version)
        self._w_pc_grid = None
        self._w_pc_cache = None

    def fold_pla(self, act):
        """Fold `act` (applied to this layer's output) into the PLA stage."""
        if not isinstance(act, PLA_ACTS):
            raise TypeError(f"PLA cannot fold {type(act).__name__}")
        O = self.out_channels
        if isinstance(act, nn.PReLU) and act.num_parameters not in (1, O):
            raise ValueError(f"PLA: PReLU has {act.num_parameters} slopes, "
                             f"{self._mx_layer_name} has {O} channels")
        if getattr(act, "inplace", False):
            act.inplace = False         # the bypass hands its input on
        if not getattr(act, "_pla_hooked", False):
            act.register_forward_hook(_pla_bypass)
            act._pla_hooked = True
        self._pla_act = (act,)

    def w_pc_on(self):
        """xblock_accum.w_quant 'int_pc': per-channel int weights."""
        return _get_xblock_cfg(self).get("w_quant", "mx") == "int_pc"

    def w_pc_free(self):
        """int_pc with a 'free' scale: the residual is a PCU multiply."""
        cfg = _get_xblock_cfg(self)
        return (cfg.get("w_quant", "mx") == "int_pc"
                and cfg.get("w_pc_scale", "free") == "free")

    def w_pc_params(self, weight=None):
        """(frac, mult, exp) of the per-channel int weights (int64 [O] on
        the CPU): hw_grids w_pc_* if set, else `w_pc_params` of `weight`
        (default the HW weight times the in_mode 'int' scale), cached per
        weight version. With PLA folded under 'free', the composite slope *
        mult must fit w_pc_mult_bits: frac leaves room for the largest
        |slope|."""
        if self._w_pc_grid is not None:
            frac, mult, exp = self._w_pc_grid
            if len(mult) != self.out_channels:
                raise ValueError(
                    f"hw_grids[{self._mx_layer_name!r}]: {len(mult)} w_pc "
                    f"multipliers for {self.out_channels} channels")
            exp = torch.tensor(exp, dtype=torch.int64)
            span = _get_xblock_cfg(self).get("w_pc_exp_span")
            if span is not None and int(exp.max() - exp.min()) > int(span):
                raise ValueError(
                    f"hw_grids[{self._mx_layer_name!r}]: w_pc_exp spans "
                    f"{int(exp.max() - exp.min())} > w_pc_exp_span {span}; "
                    f"regenerate the grids")
            return (int(frac), torch.tensor(mult, dtype=torch.int64), exp)
        cfg = _get_xblock_cfg(self)
        slope = (max(1.0, float(self.pla_alpha().abs().max()))
                 if self.pla_on() and self.w_pc_free() else 1.0)
        key = (self.weight.data_ptr(), self.weight._version, self.in_scale, slope,
               cfg.get("w_pc_scale", "free"), cfg.get("w_pc_calib", "max"),
               int(cfg.get("w_pc_mult_bits", 8)), cfg.get("w_pc_exp_span"))
        if self._w_pc_cache is not None and self._w_pc_cache[0] == key:
            return self._w_pc_cache[1]
        if weight is None:
            weight = self._hw_weight() * self._in_weight_scale()
        params = w_pc_params(weight, self.mx_specs['w_elem_format'],
                             cfg.get("w_pc_scale", "free"), cfg.get("w_pc_calib", "max"),
                             int(cfg.get("w_pc_mult_bits", 8)), slope,
                             cfg.get("w_pc_exp_span"))
        self._w_pc_cache = (key, params)
        return params

    def _w_pc_gain(self):
        """[O] float64 CPU: the PCU gain mult * 2^-frac of 'free' int_pc."""
        frac, mult, _ = self.w_pc_params()
        return mult.to(torch.float64) * 2.0 ** -int(frac)

    def _w_pc_pcu(self, e_acc):
        """One-bin PCU of a 'free' int_pc layer without PLA: P = M_o * N +
        round(b * 2^(frac - e_acc)) (half up, as the PLA bins' bias)."""
        frac, mult, _ = self.w_pc_params()
        O = mult.numel()
        bias = self._hw_bias()
        if bias is None:
            biases = torch.zeros(O, dtype=torch.int64)
        else:
            biases = _bias_to_grid(bias, int(e_acc) - int(frac), True, "cpu")
        return PLAParams(mult, mult, int(frac), "bins",
                         torch.zeros(O, 0, dtype=torch.int64), mult.view(O, 1).clone(),
                         biases.view(O, 1), _get_xblock_cfg(self).get("pla_bin_tie", "upper"))

    def pla_alpha(self):
        """Negative-side slope per output channel of the folded activation."""
        act, O = self._pla_act[0], self.out_channels
        if isinstance(act, nn.PReLU):
            a = act.weight.detach().to(torch.float64).cpu().flatten()
        elif isinstance(act, nn.LeakyReLU):
            a = torch.tensor([float(act.negative_slope)], dtype=torch.float64)
        else:
            a = torch.zeros(1, dtype=torch.float64)
        return a.expand(O).clone() if a.numel() == 1 else a

    def pla_on(self):
        """PLA configured and an activation folded (the mode decides when)."""
        return (self._pla_act is not None
                and _get_xblock_cfg(self).get("pla", "off") != "off")

    def _hw_bias(self):
        """The bias as the HW path consumes it (elementwise-quantized)."""
        if self.bias is None:
            return None
        sp = self.mx_specs
        return quantize_elemwise_op(self.bias, mx_specs=sp, round=sp['round_weight'])

    def pla_params(self, e_acc=None):
        """`PLAParams` of this layer: hw_grids multipliers, else quantized from
        the folded activation's slopes. With pla_bias 'bins' also the bins:
        hw_grids pla_bin_* if set, else `pla_bins` of the bias on the
        accumulator grid `e_acc` (default e_layer_min)."""
        cfg = _get_xblock_cfg(self)
        free = self.w_pc_free()
        if free and self._pla_grid is not None:
            # the grid's PLA multipliers already carry the weight gain
            wfrac, wmult, _ = self.w_pc_params()
            if self._w_pc_grid is None or int(self._pla_grid[0]) != wfrac \
                    or list(self._pla_grid[1]) != wmult.tolist():
                raise ValueError(
                    f"hw_grids[{self._mx_layer_name!r}]: with w_quant 'int_pc' "
                    f"'free', pla_frac / pla_m_pos must equal w_pc_frac / w_pc_mult "
                    f"(the composite PCU multiply); regenerate the grids")
        if self._pla_grid is not None:
            frac, m_pos, m_neg = self._pla_grid
            if len(m_pos) != self.out_channels:
                raise ValueError(
                    f"hw_grids[{self._mx_layer_name!r}]: {len(m_pos)} PLA "
                    f"multipliers for {self.out_channels} channels")
            m_pos = torch.tensor(m_pos, dtype=torch.int64)
            m_neg = torch.tensor(m_neg, dtype=torch.int64)
        elif free:
            # composite PCU multiply: slope * M_o, on the weight's frac
            frac, mult, _ = self.w_pc_params()
            m_pos = mult.clone()
            m_neg = _round_to_int(self.pla_alpha() * mult.to(torch.float64),
                                  "half_up").to(torch.int64)
            hi = (1 << (int(cfg.get("w_pc_mult_bits", 8)) - 1)) - 1
            if int(m_neg.abs().max()) > hi or int(m_pos.max()) > hi:
                raise ValueError(f"{self._mx_layer_name}: PLA slope * w_pc multiplier "
                                 f"does not fit w_pc_mult_bits")
        else:
            m_pos, m_neg, frac = pla_multipliers(
                self.pla_alpha(), int(cfg.get("pla_mult_bits", 8)),
                cfg.get("pla_frac_bits"))
        mode = cfg.get("pla_bias", "bins")
        if free and mode != "bins":
            raise NotImplementedError(
                f"{self._mx_layer_name}: w_quant 'int_pc' 'free' with PLA needs "
                f"pla_bias 'bins' (got {mode!r})")
        if mode != "bins":
            return PLAParams(m_pos, m_neg, int(frac), mode)
        if self._pla_bins_grid is not None:
            lists = self._pla_bins_grid
            if len({len(v) for v in lists[1]}) != 1:
                raise ValueError(f"hw_grids[{self._mx_layer_name!r}]: PLA bins "
                                 f"must have one bin count per layer")
            bounds, scales, biases = (torch.tensor(v, dtype=torch.int64).view(len(v), -1)
                                      for v in lists)
            if scales.shape[0] != self.out_channels:
                raise ValueError(
                    f"hw_grids[{self._mx_layer_name!r}]: {scales.shape[0]} PLA "
                    f"bins for {self.out_channels} channels")
        else:
            e = self.e_layer_min if e_acc is None else e_acc
            bounds, scales, biases = pla_bins(m_pos, m_neg, self._hw_bias(), int(e), int(frac),
                                              gain=self._w_pc_gain() if free else None)
        return PLAParams(m_pos, m_neg, int(frac), mode, bounds, scales, biases,
                         cfg.get("pla_bin_tie", "upper"))

    def _pla_float(self, z):
        """The folded activation in float (calibration / error references)."""
        a = self.pla_alpha().to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
        return torch.where(z >= 0, z, z * a)

    def pla_ref(self, y):
        """`y` (an FP32 reference of this conv) through the folded activation
        when the last forward applied PLA, so the two compare like for like."""
        return self._pla_float(y) if self._pla_last else y

    def _acc_note(self, path):
        """Count a forward by the path it took (tracking on only)."""
        life = self._acc_bits_life
        if life is not None:
            life["paths"][path] = life["paths"].get(path, 0) + 1

    def forward(self, x):
        self._acc_note("forward")
        if self.mx_none:
            self._acc_note("skip:mx_none")
            return super()._conv_forward(x, self.weight, self.bias)

        assert self.groups == 1, "MXConv2dHW: groups != 1 not supported"

        sp = self.mx_specs
        bs = sp['block_size']
        B, C, H, W = x.shape
        a_fmt = sp['a_elem_format']
        w_fmt = sp['w_elem_format']
        if not all(isinstance(f, str) and f.startswith('int') for f in (a_fmt, w_fmt)):
            raise RuntimeError(
                f"MXConv2dHW models integer HW; set a_elem_format and "
                f"w_elem_format to an MXINT format (int8, int10, int12, "
                f"int16, ...; a and w may differ). Got a={a_fmt!r}, w={w_fmt!r}."
            )

        cfg_early = _get_xblock_cfg(self)
        name = self._mx_layer_name or f"conv-{id(self):x}"
        hw_eval = not self.training
        raise_over = cfg_early.get('overflow', 'clamp') == 'raise' and hw_eval
        raise_win = overflow_raises(cfg_early, 'out_window') and hw_eval
        int_in = cfg_early.get('in_mode', 'mx') == 'int'
        # The kernel's input operand format: a uint8 input's codes (to 255) go
        # through MXINT16, which holds them exactly (MXINT8 would drop the LSB
        # of codes > 127); its products are those of the HW uint8 x int8.
        in_fmt = (UINT8_IN_FMT if int_in and in_int_range(cfg_early)[0] == 0
                  else a_fmt)
        if int_in:
            obs = getattr(self, '_in_scale_obs', None)
            if obs is not None:
                # in_scale pre-sweep: observe the raw input, run a float conv.
                obs[0] = max(obs[0], float(x.detach().abs().max()))
                self._acc_note("skip:in_scale_sweep")
                return self._geometry_conv(x, self._hw_weight(), self.bias, dense=True)
            if self.in_scale is not None:
                lo, hi = in_int_range(cfg_early)
                x = int_input(x, self.in_scale, check=raise_over,
                              what=f"MXConv2dHW {name}", lo=lo, hi=hi)
            elif getattr(self, '_calibration_state', None) is None:
                raise RuntimeError(
                    f"MXConv2dHW {name}: in_mode 'int' needs in_scale. Run "
                    f"`calibrate_hw_grids` or set hw_grids in_scale.")
        w_scale = self._in_weight_scale()
        pad_channels = bool(cfg_early.get('pad_channels', True))
        verbose = int(cfg_early.get('verbose', 1))
        # NPE blockify: weight per-filter flatten + activation X-block. Needs no
        # channel divisibility/padding (flatten handles any Cin; X-block is on W).
        act_blockify = cfg_early.get('act_blockify', 'channel')
        weight_blockify = cfg_early.get('weight_blockify', 'channel')
        npe = (act_blockify == "xblock" and weight_blockify == "flatten")
        if not npe and C % bs != 0:
            if not pad_channels:
                raise AssertionError(
                    f"MXConv2dHW requires in_channels ({C}) divisible by "
                    f"block_size ({bs}); set xblock_accum.pad_channels=True "
                    f"to allow zero-padding."
                )
            pad = bs - (C % bs)
            x = F.pad(x, (0, 0, 0, 0, 0, pad))           # pad C with zeros
            weight = F.pad(self._hw_weight(), (0, 0, 0, 0, 0, pad))
            if w_scale != 1.0:
                weight = weight * w_scale
            B, C, H, W = x.shape
            if verbose >= 2 and not self._pad_logged:
                print(
                    f"[MXConv2dHW {self._mx_layer_name or '?'}] zero-padding "
                    f"in_channels {C - pad} -> {C} to satisfy block_size={bs}"
                )
                self._pad_logged = True
        else:
            weight = self._hw_weight()
            if w_scale != 1.0:
                weight = weight * w_scale

        bf_in = quantize_elemwise_op(x, mx_specs=sp, round=sp['round_output'])
        bf_w = quantize_elemwise_op(weight, mx_specs=sp, round=sp['round_weight'])
        if self.bias is not None:
            bf_bias = quantize_elemwise_op(self.bias, mx_specs=sp, round=sp['round_weight'])
        else:
            bf_bias = None

        mr = self._mant_round()   # an int input is on the int8 lattice: exact either way
        w_pc = self.w_pc_on()
        w_free = w_pc and self.w_pc_free()
        if w_free and self.training and cfg_early.get('train_path', 'hw') != 'fast' \
                and getattr(self, '_calibration_state', None) is None:
            raise NotImplementedError(
                f"MXConv2dHW {name}: w_quant 'int_pc' 'free' trains with "
                f"train_path 'fast' only (the kernel's STE has no PCU gain)")
        if npe:
            # Fake-quant with the NPE blockings so extract_mxint_{xblock,flatten}
            # recover a consistent lattice (and STE grads flow). Activation blocks
            # along W (axis=3); weight flattens each filter [Cin,kH,kW]->1D.
            qi = quantize_mx_op(bf_in, sp, elem_format=in_fmt,
                                axes=[3], block_size=bs, **mr)
            flat = bf_w.reshape(bf_w.shape[0], -1)
            flat = quantize_mx_op(flat, sp, elem_format=sp['w_elem_format'],
                                  axes=[1], block_size=bs, **mr)
            qw = flat.reshape(bf_w.shape)
        else:
            qi = quantize_mx_op(bf_in, sp, elem_format=in_fmt, axes=[1], **mr)
            qw = quantize_mx_op(bf_w, sp, elem_format=sp['w_elem_format'], axes=[1], **mr)
        qw_eff = None                    # int_pc: q * s_o, the float weight
        if w_pc:
            # per output channel int codes (not MX): qw = q * 2^k_o for the
            # kernel (exact on its lattice), gain = the PCU residual. STE.
            frac, mult, exp = self.w_pc_params()
            qk, gain = w_pc_quant(bf_w, frac, mult, exp, w_fmt,
                                  'truncate' if mr else 'nearest')
            g = gain.to(bf_w.dtype).view(-1, 1, 1, 1)
            qw_eff = bf_w + (qk * g - bf_w).detach()
            qw = qw_eff if not w_free else bf_w / g + (qk - bf_w / g).detach()
        if qw.dtype == torch.bfloat16 and qi.dtype != torch.bfloat16:
            qw = qw.to(qi.dtype)
            qw_eff = None if qw_eff is None else qw_eff.to(qi.dtype)
        if self._tap_acc:
            self._last_qi, self._last_qw = qi.detach(), qw.detach()

        # Calibration short-circuit: observe Ea/Ew, fall back to FP32 blocked
        # path so downstream layers see sensible activations.
        cal = getattr(self, '_calibration_state', None)
        if cal is not None:
            cal.update(qi, qw, bs, fmt=in_fmt,
                       act_blockify=act_blockify, weight_blockify=weight_blockify,
                       w_fmt=w_fmt)
            out = self._fp32_blocked_forward(qi, qw if qw_eff is None else qw_eff, bf_bias)
            # With PLA the window sees the activated output.
            cal.update_out(self._pla_float(out) if self.pla_on() else out)
            self._acc_note("skip:calibration")
            return out

        cfg = _get_xblock_cfg(self)
        # train_path 'fast': training only, never eval (see _fast_train_forward).
        fast = self.training and cfg.get('train_path', 'hw') == 'fast'
        exp_mode = cfg.get('in_exp_mode', 'off')
        if in_exp_on(cfg) and (exp_mode == 'always'
                               or (exp_mode == 'infer' and not self.training)):
            if self.e_base_a is None:
                raise RuntimeError(
                    f"MXConv2dHW {self._mx_layer_name or '?'}: in_exp_mode="
                    f"{exp_mode!r} needs e_base_a. Run `calibrate_hw_grids` "
                    f"or set hw_grids e_base_a.")
            exp_bits = int(cfg['in_exp_bits'])
            span = (1 << exp_bits) - 1
            w_bits = int(weight_exp_bits(cfg))
            # w_exp_bits set: weights round once and their span is checked in
            # eval whatever `overflow` says (weights are offline: a clamp
            # would saturate them silently).
            w_single = cfg.get('w_exp_bits') is not None
            # 'min' (HW) anchors at the min non-zero block in eval; train and
            # 'max' keep the graceful max-anchored register.
            hw_anchor = cfg.get('in_exp_anchor', 'max') == 'min' and hw_eval
            w_blk = weight_blockify if npe else 'channel'
            a_blk = act_blockify if npe else 'channel'
            if w_pc:
                pass                    # int_pc weights: no weight register
            elif self.e_base_w is None:
                if hw_anchor:
                    self._last_e_base_w = block_exp_range(qw, bs, w_blk)[0]
                else:
                    e_w = floor_log2(float(qw.detach().abs().max()))
                    self._last_e_base_w = (None if e_w is None
                                           else e_w - ((1 << w_bits) - 1))
            base_w = (None if w_pc else
                      self.e_base_w if self.e_base_w is not None else self._last_e_base_w)
            if hw_anchor:
                base_a = self.e_base_a
            elif cfg.get('in_exp_anchor', 'max') == 'min':
                e_a = floor_log2(float(qi.detach().abs().max()))   # train: live max anchor
                base_a = self.e_base_a if e_a is None else e_a - span
            else:
                base_a = self.e_base_a
            rnd = 'truncate' if mr else 'nearest'
            if hw_anchor and raise_over and not int_in:
                check_block_exp(qi, bs, a_blk, base_a, exp_bits,
                                f"MXConv2dHW {name} input")
            if base_w is not None and hw_eval and (w_single or (hw_anchor and raise_over)):
                # max anchor: only the top can violate (low blocks re-round)
                check_block_exp(qw, bs, w_blk, base_w, w_bits, f"MXConv2dHW {name} weight",
                                check_low=hw_anchor,
                                **({"hint": WEIGHT_ANCHOR_HINT} if w_single else {}))
            if int_in:
                na = 0                               # HW int input: no block exponent
            else:
                ca, na = clamp_block_exp(qi.detach(), base_a, exp_bits, a_fmt, rnd,
                                         sync=not fast)
                qi = qi + (ca - qi).detach()         # STE: grads unchanged
            if base_w is not None:
                src = qw.detach()
                if w_single:
                    src = reround_low_blocks(src, bf_w, base_w, bs, w_blk, w_fmt, rnd)
                cw, nw = clamp_block_exp(src, base_w, w_bits, w_fmt, rnd, sync=not fast)
                if w_single:                     # changed against the MX weight
                    nw = (cw != qw.detach()).sum()
                    nw = nw if fast else int(nw.item())
                qw = qw + (cw - qw).detach()
            else:
                nw = 0
            # A new list: with sync=False the counts are tensors, never added
            # to in place (see _count_sat).
            cut_a, cut_w = self._in_exp_cut_life
            self._in_exp_cut_life = [cut_a + na, cut_w + nw]
            if self._tap_acc:
                self._last_qi, self._last_qw = qi.detach(), qw.detach()

        if hw_eval and cfg.get('w_exp_bits') is not None and not w_pc:
            self._count_zeroed(weight, qw, name, verbose)

        e_min = self.e_layer_min if self.e_layer_min is not None else cfg.get('e_layer_min')
        if e_min is None:
            raise RuntimeError(
                f"MXConv2dHW: e_layer_min is unset. Run "
                f"`calibrate_e_layer_min(model, loader)` or set "
                f"`xblock_accum.e_layer_min` in config."
            )

        name = self._mx_layer_name or f"conv-{id(self):x}"
        win_mode = cfg.get('out_window', 'off')
        apply_win = (win_mode == 'always'
                     or (win_mode == 'infer' and not self.training))
        if apply_win and self.e_qa_out is None:
            raise RuntimeError(
                f"MXConv2dHW {name}: out_window={win_mode!r} needs e_qa_out. "
                f"Run `calibrate_hw_grids(model, loader)` first."
            )
        e_qa_out = int(self.e_qa_out) if apply_win else None
        if apply_win and cfg.get('static_shift_bits') is not None:
            check_static_shift(e_qa_out, cfg['static_shift_bits'], a_fmt, f"MXConv2dHW {name}",
                               w_fmt)
        apply_pla = (self.pla_on() and cfg.get('pla') == 'infer'
                     and not self.training)
        if apply_pla and not apply_win:
            raise RuntimeError(f"MXConv2dHW {name}: pla needs the output window on")
        self._pla_last = apply_pla
        if apply_win and not self.training and self._win_calls is not None:
            self._win_calls += 1
            if self._win_calls > self.hw_calls:
                raise RuntimeError(
                    f"MXConv2dHW {name}: called {self._win_calls} times in one "
                    f"forward with the output window on, but its grid is for "
                    f"{self.hw_calls}. hw_grids holds one grid per layer. If "
                    f"every call sees the same kind of input (e.g. a feature "
                    f"extractor run on both images), calibrate the grid over "
                    f"all calls (calibrate_hw_grids does) or set "
                    f"\"calls\": {self._win_calls} in its hw_grids entry."
                )
        if verbose >= 2 and not self._hw_logged:
            print(
                f"[MXConv2dHW {name}] HW path active | "
                f"in={C} out={qw.shape[0]} k={tuple(self.kernel_size)} "
                f"stride={tuple(self.stride)} pad={tuple(self.padding)} | "
                f"bits={cfg['bits']} sat_mode={cfg['sat_mode']} "
                f"e_layer_min={int(e_min)} backend={cfg['backend']} "
                f"out_window={win_mode} e_qa_out={self.e_qa_out} "
                f"train_path={cfg.get('train_path', 'hw')}"
            )
            self._hw_logged = True

        win_bits = resolve_out_window_bits(cfg, a_fmt) if apply_win else None
        sat_word = out_window_sat_word(cfg, a_fmt) if apply_win else None
        # int_pc 'free': the gain is the PCU multiply. PLA merges it (composite
        # multipliers); else a one-bin PCU with the window, a float multiply
        # without it (the kernel then runs bias-free, the bias added after).
        pcu = None
        gain_after = False
        if apply_pla:
            pcu = self.pla_params(int(e_min))
        elif w_free and apply_win:
            pcu = self._w_pc_pcu(int(e_min))
        elif w_free:
            gain_after = True
        if self._acc_bits_life is not None:
            self._acc_note("train_fast" if fast else "hw")
            self._track_acc_bits(qi, qw, None if gain_after else bf_bias, int(e_min))
        if fast:
            out, sat_count, total = self._fast_train_forward(
                qi, qw if qw_eff is None else qw_eff, bf_bias, int(e_min), cfg, e_qa_out, win_bits, sat_word)
        else:
            stats = {"want_acc": True} if self._tap_acc else {}
            geom = self._hw_geom()
            out = hw_fxp_conv2d(
                qi, qw, None if gain_after else bf_bias,
                e_layer_min=int(e_min),
                bs=bs,
                bits=cfg['bits'],
                sat_mode=cfg['sat_mode'],
                ste_mask=cfg['ste_mask'],
                stride=geom['stride'],
                padding=geom['padding'],
                dilation=geom['dilation'],
                in_dil=geom['in_dil'],
                in_extra=geom['in_extra'],
                backend=cfg['backend'],
                stats_sink=stats,
                fmt=in_fmt,
                w_fmt=w_fmt,
                act_blockify=act_blockify,
                weight_blockify=weight_blockify,
                npe_triton_variant=cfg.get('npe_triton_variant', 'reuse'),
                e_qa_out=e_qa_out,
                win_bits=win_bits,
                out_round=cfg.get('out_round', 'floor'),
                pla=pcu,
                bias_round=cfg.get('bias_round', 'even'),
                sat_word=sat_word,
            )
            if self._tap_acc:
                self._last_acc = stats.get('acc')
                self._last_sat = stats.get('sat_map')
                self._last_win = stats.get('win')
                self._last_win_sat = stats.get('win_sat_map')
            self._win_sat_seen_life = (self._win_sat_seen_life
                                       + int(stats.get('win_sat_count', 0)))
            sat_count = int(stats.get('sat_count', 0))
            total = int(stats.get('total', 0))
            if gain_after:
                g = self._w_pc_gain().to(device=out.device, dtype=out.dtype)
                out = out * g.view(1, -1, 1, 1)
                if bf_bias is not None:
                    out = out + bf_bias.to(out.dtype).view(1, -1, 1, 1)
            if raise_over and sat_count:
                raise RuntimeError(
                    f"MXConv2dHW {name}: {sat_count}/{total} outputs overflowed the "
                    f"{cfg['bits']}b accumulator (e_layer_min={int(e_min)}). HW wraps "
                    f"(PTQ contract violation, xblock_accum.overflow 'raise').")
            if raise_win and stats.get('win_sat_count', 0):
                raise RuntimeError(
                    f"MXConv2dHW {name}: {int(stats['win_sat_count'])}/{total} outputs "
                    f"outside the {win_bits}b output window "
                    f"(e_qa_out={e_qa_out}, xblock_accum.overflow 'raise'). Recalibrate, "
                    f"raise out_margin_bits, or set overflow_saturate [\"out_window\"] "
                    f"(HW saturates the window).")
        self._count_sat(sat_count, total, name, cfg_early)

        out = quantize_elemwise_op(out, mx_specs=sp, round=sp['round_output'])
        if apply_pla:
            out._pla_folded = True      # the folded activation passes it on
        return out

    def _count_zeroed(self, weight, qw, name, verbose):
        """Filters the weight register zeroed (non-zero, all codes 0), kept in
        `w_zeroed` and logged once per layer at verbose >= 1: a narrow
        register (SE=1) zeroes a filter far below the layer's weight max."""
        self.w_zeroed = zeroed_filters(weight, qw)
        if self.w_zeroed and verbose >= 1 and not self._w_zeroed_logged:
            print(f"[MXConv2dHW {name}] {self.w_zeroed}/{qw.shape[0]} filters "
                  f"quantize to all zero (far below the layer's weight max under "
                  f"w_exp_bits {_get_xblock_cfg(self)['w_exp_bits']}); they output "
                  f"their bias only")
            self._w_zeroed_logged = True

    def _count_sat(self, sat_count, total, name, cfg):
        """Accumulator saturation counters and their sampled log. `sat_count`
        is an int, or a 0-d tensor (fast path): it is read on the host only
        when a log line prints it, so counting never waits on the device.
        A tensor counter is replaced, never added to in place: a caller that
        saved it (mx_debug) keeps its value."""
        self._fwd_count += 1
        self._sat_total_life += total
        self._sat_seen_life = self._sat_seen_life + sat_count
        self._sat_total_window += total
        self._sat_seen_window = self._sat_seen_window + sat_count

        verbose = int(cfg.get('verbose', 1))
        if verbose >= 2 and sat_count > 0:
            pct = 100.0 * int(sat_count) / max(total, 1)
            print(
                f"[MXConv2dHW {name}] saturated {int(sat_count)}/{total} "
                f"outputs ({pct:.2f}%) this forward"
            )
        elif verbose >= 1:
            sample_every = int(cfg.get('verbose_sample_every', 100))
            if self._fwd_count % sample_every == 0 and self._sat_seen_window > 0:
                seen = int(self._sat_seen_window)
                pct = 100.0 * seen / max(self._sat_total_window, 1)
                print(
                    f"[MXConv2dHW {name}] sat sample over last {sample_every} "
                    f"forwards: {seen}/{self._sat_total_window} "
                    f"outputs ({pct:.3f}%)"
                )
                self._sat_seen_window = 0
                self._sat_total_window = 0

    def _fast_train_forward(self, qi, qw, bf_bias, e_min, cfg, e_qa_out, win_bits,
                            sat_word):
        """xblock_accum.train_path 'fast', training only. The HW path's MX
        operands (blockify, block exponents, in_exp clamp) go through a float
        conv (cuDNN, tensor cores) instead of the bit-exact kernel; what the
        kernel does after its sum is applied to the float result as
        fake-quant: the bias on the accumulator grid 2^e_min, the `bits`
        accumulator range, and with the window on `_apply_out_window` itself.
        Backward is the kernel's STE: the conv's gradient, zero on saturated
        lanes with ste_mask; the window and bias grid pass it through.

        It differs from the kernel only in the sum: the range is checked on
        the final sum (the kernel saturates per product, HW wraps), a product
        below the grid is not floored, and fp32 adds in another order (exact
        while the partial sums fit 24 bits). The conv runs in fp32 with
        autocast off (`_float_conv`): a bf16 sum would round to 8 bits. No
        host sync.
        Returns (out, saturated count as a 0-d tensor, total)."""
        scale = 2.0 ** e_min
        bias = None
        if bf_bias is not None:
            half_up = cfg.get('bias_round', 'even') == 'half_up'
            b_grid = _bias_to_grid(bf_bias, e_min, half_up, bf_bias.device)
            bias = bf_bias + (b_grid.to(bf_bias.dtype) * scale - bf_bias).detach()
        out = self._float_conv(qi, qw, bias, dense=True)
        lo, hi = signed_range(cfg['bits'])
        clamped, sat = _sat(out, lo * scale, hi * scale)
        if cfg['ste_mask']:
            out = torch.where(sat, clamped.detach(), out)
        else:
            out = out + (clamped - out).detach()
        if e_qa_out is not None:
            out = self._window_fake_quant(out, e_min, e_qa_out, win_bits,
                                          cfg.get('out_round', 'floor'), sat_word)
        if self._tap_acc:               # the sim taps are the kernel's; none here
            self._last_acc = self._last_sat = self._last_win = self._last_win_sat = None
        # Back to the input's type after the window, as the kernel does.
        return out.to(qi.dtype), sat.sum(), sat.numel()

    def _window_fake_quant(self, out, e_acc, e_qa_out, win_bits, out_round, sat_word):
        """The output window on a float result on the accumulator grid
        2^e_acc: the word through `_apply_out_window` (the kernel's window,
        the one implementation), back to float, STE. Counts saturated
        outputs as a tensor (replaced, not added to in place: _count_sat)."""
        scale = 2.0 ** e_acc
        # The float sum on its integer grid (exact: |acc| < 2^bits <= 2^53).
        acc = torch.round(out.detach().double() / scale).to(torch.int64)
        word, win_sat = _apply_out_window(acc, e_acc, e_qa_out, win_bits, out_round,
                                          sat_word)
        self._win_sat_seen_life = self._win_sat_seen_life + win_sat.sum()
        y = word.to(out.dtype) * 2.0 ** e_qa_out
        return out + (y - out).detach()

    def _fp32_blocked_forward(self, qi, qw, bf_bias):
        """Float reference conv used only while calibrating `e_layer_min`.
        train_path 'hw' (default): in the input's type under the caller's
        autocast, as before train_path existed (a bf16 model sums in bf16).
        'fast': the fast path's fp32 sum with autocast off, so the grids it
        picks are the ones it trains on, cast back to the input's type."""
        sp = self.mx_specs
        if _get_xblock_cfg(self).get('train_path', 'hw') == 'fast':
            out = self._float_conv(qi, qw, bf_bias).to(qi.dtype)
        else:
            out = self._geometry_conv(qi, qw, bf_bias)
        return quantize_elemwise_op(out, mx_specs=sp, round=sp['round_output'])

    @torch.no_grad()
    def _track_acc_bits(self, qi, qw, bias, e_min):
        """Update `_acc_bits_life` {final, bound, calls}, final/bound in LSBs of 2^e_min: the
        final word |sum + bias| and |bias| + sum|products|, which no partial
        sum of any order exceeds. Float conv of the kernel operands: exact
        to fp32 rounding, plenty for a bit count."""
        lsb = 2.0 ** -int(e_min)
        b = None if bias is None else bias.detach().float()
        fin = self._float_conv(qi.detach(), qw.detach(), b, dense=True)
        bnd = self._float_conv(qi.detach().abs(), qw.detach().abs(),
                               None if b is None else b.abs(), dense=True)
        # In place: DataParallel replicas share this list (shallow __dict__
        # copy), so a reassignment on a replica would be lost.
        life = self._acc_bits_life
        life["final"] = max(life["final"], float(fin.abs().amax()) * lsb)
        life["bound"] = max(life["bound"], float(bnd.amax()) * lsb)
        life["calls"] += 1

    def _float_conv(self, qi, qw, bias, dense=False):
        """`_geometry_conv` in fp32 with autocast off: under AMP, or on a
        bf16 model, F.conv2d would return a bf16 sum (8 bits), not the
        kernel's fp32 one. TF32 still runs it on the tensor cores. Returns
        fp32: the caller casts back to the input's type at the end, as the
        kernel does after its window."""
        with torch.autocast(qi.device.type, enabled=False):
            return self._geometry_conv(qi.float(), qw.float(),
                                       None if bias is None else bias.float(), dense)

    def _geometry_conv(self, qi, qw, bias, dense=False):
        """Float conv on the geometry the kernel runs (the convT
        zero-insert included, exact): the one owner of that geometry.
        `dense`: always F.conv2d (the fast training path on the MX operands,
        the in_scale pre-sweep on the raw input). Else calibration's
        reference: the channel-blocked einsum when Cin splits into blocks,
        F.conv2d otherwise. Same sum, another order."""
        geom = self._hw_geom()
        qi = dilate_input(qi, geom['in_dil'], geom['in_extra'])
        if dense or qi.shape[1] % self.mx_specs['block_size'] != 0:
            return F.conv2d(qi, qw, bias, geom['stride'], geom['padding'],
                            geom['dilation'], self.groups)
        return self._channel_blocked_conv(qi, qw, bias, geom)

    def _channel_blocked_conv(self, qi, qw, bias, geom):
        """The conv as a sum over Cin blocks of `block_size` (calibration's
        reference order). `qi` already zero-inserted."""
        bs = self.mx_specs['block_size']
        H, W = qi.shape[-2:]
        B = qi.shape[0]
        C = qi.shape[1]
        O = qw.shape[0]
        kH, kW = qw.shape[2], qw.shape[3]
        kK = kH * kW
        nb = C // bs

        x_unf = F.unfold(qi, (kH, kW),
                         dilation=geom['dilation'],
                         padding=geom['padding'],
                         stride=geom['stride'])
        L = x_unf.shape[-1]
        x_b = x_unf.view(B, nb, bs, kK, L)
        w_b = qw.view(O, nb, bs, kK)
        out = torch.einsum('bnkpl,onkp->bol', x_b, w_b)

        sH, sW = geom['stride']
        pH, pW = geom['padding']
        dH, dW = geom['dilation']
        H_out = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
        W_out = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1
        out = out.view(B, O, H_out, W_out)
        if bias is not None:
            out = out + bias.view(1, -1, 1, 1)
        return out
