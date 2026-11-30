"""HW path for ConvTranspose2d: a zero-insert conv on the MXConv2dHW path.

ConvTranspose2d(k, s, p, output_padding, dilation d) equals a stride-1 conv
over the input with s-1 zeros inserted between neighbours (plus
output_padding zeros at the bottom/right), padding d(k-1)-p, and the weight
transposed to [Cout, Cin, k, k] and flipped in both spatial dims.

`MXConvTranspose2dHW` is MXConv2dHW with two overrides and nothing else:
  * `_hw_weight`: that weight re-layout (the parameter stays in convT layout
    [Cin, Cout, k, k], so state_dict keys/shapes match nn.ConvTranspose2d and
    QAT gradients reach it);
  * `_hw_geom`: that conv geometry, with the zero-insert as in_dil/in_extra.

The input is MX-quantized on the real (undilated) tensor by the normal
MXConv2dHW act path, whatever the act blockify; the kernel inserts the zeros
after extracting the ints and exponents (`dilate_input`). Window, hw_grids,
calibration, stats and taps are the MXConv2dHW ones, keyed by the layer name.

Grouped / depthwise convT (groups > 1) runs as a dense conv with a
block-diagonal weight (zeros off the group blocks): zero products add
nothing, and each flattened filter holds only its own group's weights, so
its blocks are that filter's. An approximation until HW answers how the NPE
runs grouped convT (blocking of a 16-weight filter, order): exact only if HW
runs it as that dense conv. Cost: `groups` x the dense MACs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair

from mx_layers_blocked import MXConv2dHW


class MXConvTranspose2dHW(MXConv2dHW):
    """HW-faithful fixed-point ConvTranspose2d (zero-insert lowering)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, output_padding=0, groups=1, bias=True, dilation=1,
                 mx_specs=None, name=None):
        if in_channels % groups or out_channels % groups:
            raise ValueError(f"MXConvTranspose2dHW: groups={groups} must divide "
                             f"in/out channels ({in_channels}, {out_channels})")
        super().__init__(in_channels, out_channels, kernel_size, stride=stride,
                         padding=padding, dilation=dilation, bias=bias,
                         mx_specs=mx_specs, name=name)
        self.output_padding = _pair(output_padding)
        for k, d, p in zip(self.kernel_size, self.dilation, self.padding):
            if d * (k - 1) < p:
                raise NotImplementedError(
                    f"MXConvTranspose2dHW: padding {self.padding} larger than "
                    f"dilation*(kernel-1) needs an output crop; not supported.")
        # convT layout, initialized as nn.ConvTranspose2d does.
        self.conv_groups = int(groups)
        self.weight = nn.Parameter(self.weight.new_empty(
            in_channels, out_channels // groups, *self.kernel_size))
        self.reset_parameters()

    def _hw_weight(self):
        w = self.weight.flip(-1, -2)                     # [Cin, Cout/G, k, k]
        G = self.conv_groups
        if G == 1:
            return w.transpose(0, 1)
        ig, og = w.shape[0] // G, w.shape[1]
        wg = w.reshape(G, ig, og, *w.shape[2:]).transpose(1, 2)   # [G, og, ig, k, k]
        dense = w.new_zeros(G, og, G, ig, *w.shape[2:])
        idx = torch.arange(G, device=w.device)
        dense[idx, :, idx] = wg                          # block diagonal
        return dense.reshape(G * og, G * ig, *w.shape[2:])

    def _hw_geom(self):
        return dict(
            stride=(1, 1),
            padding=tuple(d * (k - 1) - p for k, d, p in
                          zip(self.kernel_size, self.dilation, self.padding)),
            dilation=self.dilation,
            in_dil=self.stride,
            in_extra=self.output_padding,
        )

    def forward(self, x):
        if self.mx_none:
            return F.conv_transpose2d(x, self.weight, self.bias, self.stride,
                                      self.padding, self.output_padding,
                                      self.conv_groups, self.dilation)
        return super().forward(x)
