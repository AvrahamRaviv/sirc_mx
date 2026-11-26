# Single-op MX Simulator

## Goal

Run each HW op alone, on tiny tensors, through two independent implementations,
the MX lib (ALG) and the HW implementation, and compare every intermediate
value. The scope is the three ops DOF needs: **conv**, **convT** (zero-insert +
conv), and **warp**.

## Files

| file | what |
|---|---|
| `cases.py` | the case table: one op per case, tiny shapes, fixed seed. Also `Warp`, the float spec of the warp |
| `taps.py` | `tap(taps, name, t)` logs a value at any point; `show(taps)` prints them in order |
| `main_ALG.py` | ALG side: MX lib only, one function per op (`conv`, `convt`, `warp`) |
| `main_HW.py` | HW side: wires in the HW team's `hw/npe_mx_emu`: conv (dense and depthwise, padding, dilation; PLA via a labelled bins stand-in), convT (`CalibratedMXConvTranspose2d`) and warp (`CalibratedMXWarp`) run on their code |
| `hw_vs_alg_check.py` | one test vector per known ALG-vs-HW arithmetic difference; prints numbers. Rerun on each HW drop. `--only warp`: the warp vectors (T12) alone |
| `warp_vectors.py` | the T12 warp vectors: label, printed text, each side's values and the value the HW answer gives |
| `hw/` | HW team code, **never hand-edited here**: `npe_mx_emu/` package (each line from one of their drops or their own commit, see HW side), their `README.md` and confluence guide (with their answers to the review table), `QA.md` (their answers to our later questions), `warp_hw_questions_and_answers.md` (their warp answers: the HW spec of the warp), `PLAN.md` (their PT2E plan), `EL_nb/` their notebooks |
| `sim_config.py` | loads the one framework config both sides read (pure json, no MX lib; per-call-site fxp lists by the lib's pure rule, `fixed_point/fxp_sites.py`) |
| `sim_cli.py` | what the CLIs share: the exit codes, and the many-case loop that reports each refusal and goes on |
| `mx_config_npe_e4.json` | `mx_config_dof.json` with `scale_bits: 4`, the NPE exponent width |
| `mx_config_npe_e4_pla.json` | npe_e4 + output window + PLA in HW bin form, `hw_grids` for `conv_prelu`, `conv_relu`, `conv_prelu_negb` |
| `mx_config_npe_hw_exact.json` (+ `_nearest`, `_in`) | the lib's HW-exact switches M1-M8 (from `mx_config_dof_run_hw_exact.json`) with `hw_grids` for the conv cases; `_nearest`: mantissa round to nearest (the truncate share); `_in`: first-layer integer input (`in_mode int`, POT scale) |
| `mx_config_npe_hw_exact_se1.json` | npe_hw_exact + SE=1 weights (`w_exp_bits: 1`, `in_exp_anchor: "max"`, in the global block and the `input_layer` group: `gen_hw_grids.py --set-groups input_layer`), `hw_grids` for `conv_oc_gain`, `conv3x3_p0_bias`, `conv_prelu` ("SE=1 weights" below) |
| `gen_hw_grids.py` | writes a config's `hw_grids` from an OFFLINE lib calibration on seeds 1-8 (never the test seed). The sim itself never calibrates |
| `main.py` | runs both sides, compares the shared taps in order, names the first that differs |
| `infer_dof/` | not the sim: one framework config per DOF inference experiment, to make its HW grids from (its `README.md`) |

The rounding copies in `cases.py`, `hw_vs_alg_check.py` and `warp_vectors.py`
are on purpose: they are spec references kept independent of the lib (as
`main_HW.py` rule 1), so never route them through
`fixed_point/fxp_quant._round_to_int`.

## Taps

| op | taps (ALG order) |
|---|---|
| conv | `x w a_int a_exp w_int w_exp acc sat out` |
| convt | `x w a_int a_exp w_int w_exp out` (HW adds `x_dil`) |
| warp | `x flow ref_code grid_code out_pre out_code out` (HW: the same names but `out_pre`, see HW warp) |

- **conv**:
  - Integer form: `value = mant * 2^(E-6)` and `code = E + 127`.
  - NPE blocking of 32: activations along W; weights per filter, flattened C-major.
  - `acc` is the int64 word of the 48-bit saturating accumulator, with LSB `2^-20`.
- **convT**:
  - `xblock_accum.convT = "hw"`: the lib's `MXConvTranspose2dHW` quantizes the compact input (blocks along W), zero-inserts the extracted operand and runs the HW conv. Taps as conv; `w_int` / `w_exp` are its equivalent conv weight `[O, Cin, kH, kW]`. HW confirmed this order (quantize compact, zeros never in a block).
  - Otherwise plain MX blocked along Cin with fp32 accumulation: only `out` compares, as float.
  - HW side: their `CalibratedMXConvTranspose2d` (HW side, below). Taps as their conv, plus `x_dil` / `x_dil_exp`: the activation mantissas and exponents after their zero insert and pad.
  - HW answered the open question "quantize before or after the zero insert?": the compact input is quantized first; the stride zeros and the border pad are `(0, 0)` pairs inserted after quantization into the aligned streams, never in a block (`hw/README.md`, "Geometry options"; QA Q7).
- **warp** (the HW spec: `hw/warp_hw_questions_and_answers.md`):
  - `ref` is int8 with a static scale (Q6).
  - `grid` is Q8.8: a displacement in px, channel 0 = x (relative motion, Q3).
  - Bilinear with 8-bit weights per axis. Border (`cases.Warp`, Q1, Q2, Q10): the
    whole sample position saturates to the frame, `[0, W-1] x [0, H-1]`, and the
    +1 neighbour of the last row / column is that row / column again: edge
    replication, zero motion returns the frame, no padding.
  - `out` is int8 with a static scale, when the warp entry has an `output` fxp. With none (the
    `hw_exact` and `dof_run` configs), or one the lib reads as off (`false`, `null`,
    `{"enabled": false}`), the lib leaves the warp result unrounded: ALG `out` is
    `out_pre`, there is no `out_code`, and the run prints a line saying so (`main_ALG.warp_out_note`).
  - Each step rounds by its fxp's `round` and saturates. The shipped configs say
    `half_away` (ties away from zero); HW rounds the grid word (in the producing
    layer) and the output half up, ties toward +inf (Q5, Q7), which the lib's
    fxp `round: "half_up"` gives (opt-in, default unchanged).

## Usage

```bash
python cases.py                      # list cases
python main_ALG.py -m conv3x3        # one case, ALG taps (mx_config_dof.json)
python main_ALG.py -m conv3x3 --config mx_config_dof_npe_int6.json
python main_ALG.py -m convt --layer model.block2.conv1   # use that entry's group
python main_ALG.py -m conv3x3 --backend python           # step into the python ref
python main_ALG.py -m warp           # every warp case
python main.py -m all                # both sides compared
python main.py -m warp --config mx_config_npe_e4.json   # warp: ALG vs their emulator, per stage
python hw_vs_alg_check.py --only warp                    # warp vectors, one per HW question
python main.py -m conv3x3_p0 --config mx_config_npe_e4.json   # HW conv runs at 4-bit exp
python main.py -m conv3x3_p0 --config mx_config_npe_e4.json --input both   # float vs integer input
pytest ../tests/test_sim_ops.py      # ALG taps explain ALG output
```

Over many cases (`-m all`, an op), `main.py`, `main_HW.py` and `main_ALG.py`
run every case (`main_HW` and `main_ALG` through one loop, `sim_cli.run_each`;
`main.py` loops over both sides itself and reports each case by the same
`sim_cli` rule, `not_run`). A case a side refuses (`sim_config.REFUSED`: their code cannot run it, the
config lacks what the sim reads, such as static grids, or a per-site fxp list
does not hold one spec per call site, the lib's error,
`sim_config.SiteListError`) prints `refused: <why>`
and the run goes on; any other error prints `FAILED` with its traceback and
the run goes on. The last line names the refused and failed cases. A config
the sim refuses at load prints `refused: <why>`. These missing config entries
are refusals that name the entry and why (`sim_config.require`), not a
`KeyError`: the warp entry's inputs and their fxp (`sim_config.warp_sites`),
HW's ref/grid `total_bits`, and the PLA keys HW's bins read. A grid the lib
itself rejects (`fixed_point/hw_grids.check_hw_grid`) is still the lib's
`ValueError`, a failure.

Exit codes, one meaning in `main.py`, `main_HW.py`, `main_ALG.py` and
`hw_vs_alg_check.py` (`sim_cli.py`):

| code | meaning |
|---|---|
| 0 | every case (section) ran clean |
| 1 | a failure (an error that is not a refusal) or a mismatch |
| 2 | something was refused or skipped (a case, a section, the config), nothing failed (an argparse usage error also exits 2) |
| 3 | `main.py` only: everything ran, only float taps differ |

A refusal is never a pass: it never exits 0.

## HW side (npe_mx_emu)

`main_HW.conv` runs their flow as in their notebook:
1. `MXObserver(mode="mx")` on x and on w (`per_row_flatten=True`: blocks
   per flattened kernel, as their quantizer) gives `x_cal` and `w_cal`.
2. `LayerMXQParams` → `CalibratedMXConv2d` → `calibrate()` → `forward(x)`.
3. `out = out_raw * 2^-output_scale_log2`.

Their intermediates are tapped without touching their code: a forward pre-hook
catches the MX input, and a pass-through wrapper on `bcu` keeps each `p_sum`.
Their format is not ALG's (e4bm8: per-tensor calibrate offset, floor log2,
unsigned exponent with wrap, mantissa truncate, int64 acc with two's-complement
wrap, PCU round half up, 24-bit clamp, output grid 2^-12), so their integer
taps are `hw_*` and only `out` is compared.

Input mode: `--input float` feeds the float tensor (what the MX lib sees in
training). `--input int --x-frac F` first snaps x to the grid 2^-F, giving an
integer tensor as the NPE receives it; both sides get the same tensor.
`--input both` prints HW-ALG for each. Their forward rounds `x * 2^x_cal` only
for an input layer (`is_input_layer`); the sim's layer is not one, so
`pre_round_moved` only counts elements off that integer grid.

Exponent width: `mx_specs.scale_bits` drives both sides. ALG decodes the
exponent code as `E + 2^(n-1)-1`. HW maps the config to their `mx_type`
`mx-e{scale_bits}bm{N}` (e4bm8, e6bm8, e8bm8; the wrap mask comes with the
type) and `block_size`, and refuses a type they don't have. Conv runs int8
mantissas only: their `mx-e4bm16` is the warp's 16-bit lane (grid and
weights), and their conv on it gives wrong numbers without an error, so
`hw_format` refuses it; another width is refused as a type they lack. The NPE
width is 4 bits: `--config mx_config_npe_e4.json`.
Accumulator width: `xblock_accum.bits`, one of their `SUPPORTED_ACC_WIDTHS`
(46, 48, 54, 56), else refused. Fixed inside their code (their API has no
parameter): PCU clamp 24 bits (`main_HW.HW_FIXED`).

Geometry is theirs, with torch's meaning (`hw/README.md`, "Geometry
options"): padding and kernel dilation are `(0, 0)` pairs inserted after
quantization into the aligned streams (padding at the activation border,
dilation between the kernel taps of each filter); no case is refused for
them any more. A case whose params hold `groups == Cin == O` (weight
`[O, 1, k, k]`) runs their `CalibratedMXDepthwiseConv2d` (one padded block
per filter, QA Q8); any other grouping is refused. No table case is
depthwise: the lib's HW conv takes `groups == 1` only, so the tests run it
on HW alone, against float.

convT (`main_HW.convt`): their `CalibratedMXConvTranspose2d`, built on the
same blocks as conv (`_hw_setup`, `_run_hw_layer`, `_tap_hw`). The weight
goes in torch layout `[Cin, O, k, k]`; their `load_mx_weight` transposes and
flips it before quantizing, and the observer sees that converted kernel
(`main_HW.convt_weight`, per their docstring: its blocks run per OC,
C-major). From the config's `hw_grids`, `e_base_w` is the lib's equivalent
conv weight base, the same layout. Their code refuses `groups != 1` and
`output_padding != 0`; the sim names it (`HW convT: npe_mx_emu: ...`), a
refusal (`convt_k3_s2`). ALG's convT, unless `xblock_accum.convT` is
`"hw"`, blocks along Cin and accumulates in fp32, so only `out` compares,
as float.

On `mx_config_npe_e4.json` (2026-11-19), out max |HW - ALG| / max |float|:
conv 2.7-3.0 %, convT 1.8-2.6 % (k4 s2 p1, k2 s2 p0, k3 s2 p1, k3 s2 p1 d2);
HW against float: conv <= 3.0 %, depthwise <= 2.5 %, convT <= 2.3 %.

- Decision (2026-11-19, owner "A"): the drop of 2026-11-19 (convT, padding,
  dilation) is a 3-way merge into `hw/npe_mx_emu`: base their 2026-11-05
  delivery (7fccb9e), ours main, theirs the drop. Each merged file is the
  drop's except exactly the hunks of 257a52e (their own warp fixes of
  2026-11-15); `calib.py` and `observers.py` are not in the drop and stay.
  Rejected: a verbatim copy, because the drop was built on 7fccb9e and would
  revert the agreed warp fixes. `tests/test_sim_ops.py` pins their warp bit
  for bit (`WARP_PIN`). The drop's `mxpt2e/`, `ir/`, `graph_extraction/` and
  `docs/` are left out (owner "Y").

## HW warp (npe_mx_emu)

The HW spec of the warp is their answers, `hw/warp_hw_questions_and_answers.md`
(Q11: their corrected BCU -> PCU emulator is the reference). `main_HW.warp`
runs their `CalibratedMXWarp.forward(reference, grid, frac_bits)`; nothing of
theirs is reimplemented or edited:
1. Inputs from the case: `reference = x / ref_scale` in code units (their
   packer rounds it and clamps to int8 [-128, 127], Q6); `grid` = the flow as
   the int16 relative-motion word in the config's Q format, as the producing
   layer's PCU gives it: `floor(flow * 2^frac + 1/2)`, ties toward +inf,
   saturated to the grid word (`main_HW.grid_word`, Q3, Q5, Q7).
2. Config: the fraction bits (frx, fry) from the warp entry's grid fxp at
   call site 0 (a per-site list must hold one spec per call site, by the lib's
   rule in `fixed_point/fxp_sites.py`, else refused; the sim runs one forward,
   so both sides use site 0; `call_sites` is tapped), passed to their code;
   accumulator width from `xblock_accum.bits` (the BCU conv uses).
3. Setup: `LayerMXQParams(x_cal=0, w_cal=0, out_cal)`, with `out_cal =
   log2(ref_scale / out_scale)`: their PCU only shifts, so out step = ref step
   * 2^-out_cal. Their forward builds the PCU c_structs from the fraction bits
   (int8 output, relux 8) and applies the PCU: round half up, int8 saturate.
4. Taps, by pass-through wrappers on `pack_warp_reference`, `pack_warp_grid`,
   `trc` and `bcu`: `ref_code`, `grid_code`, `frac_bits`, `hw_weights`,
   `hw_corners`, `hw_acc` (bcu's int64 p_sum, taken inside their loop),
   `out_shift`, `out_code` (their int64 PCU output) and
   `out = out_code * out_scale`. `ref_code`, `grid_code`, `out_code` and `out`
   are the same names as ALG's, so the generic compare checks them bit for bit.

Refused (a named `NotImplementedError`, never their `ValueError`), because
their code does not take it: more than one frame (Q8: one frame and one grid
per call), a grid of another size (Q10), a non-finite reference, a reference
that is not signed 8-bit (their uint8 lane needs a uint8 tensor, whose
float-to-code rounding is open, Q5), an output fxp that is not int8, a grid
wider than int16 or with fraction bits outside 0..8 (Q3), and an out / ref
step that is not a power of two (`warp_subpix`: the PCU multiplier format is
open, Q7).

main.py adds the accumulator in reference code units, inside the frame and on
the border, labelled with the questions it bears on, and the lines a reader
must not miss: frx + fry = 16 makes the zero-fraction weight 2^16, which
their int64 weight holds and a plain 16-bit field does not (open, Q4).

Result on `mx_config_npe_e4.json`: every warp case HW runs agrees with ALG
on ref, grid and acc (border included); `out_code` differs only on a
negative tie (`warp_half_pixel`, `warp_neg_frac`, `warp_oob`), because that
config rounds the output half away and HW half up. With the warp's grid and
output fxp at `round: "half_up"` every one is bit-exact. The DOF HW config
`infer_dof/se4_warp_convT_hw.json` rounds the warp reference, grid and
output and the model out_quant half up (2026-11-17): every warp case HW runs
is bit-exact there, and no resolved T12 vector is off. Configs with no
output fxp (`hw_exact`, `dof_run`) leave ALG's out unrounded, against HW's
int8 (a float difference, said by the run).

`hw_vs_alg_check.py` T12 has one vector per question, labelled `[D<n> | HW
Q<m>]` (built in `warp_vectors.py`, which keeps each vector's ALG and HW
values for the tests), each with the value the HW answer gives, worked out
from the answer (never from their code), and whether the answer is
`resolved` or what it leaves `open`. Then it names the resolved vectors where
ALG, or their emulator, is off the answer, and the open ones:

| vector | question | status |
|---|---|---|
| D1 border, far edge (y = H-1+0.25 -> the edge pixel) | Q1 | resolved |
| D1 border, near edge (x = -0.25 -> the edge pixel, as their emulator clamps) | Q1 | open: negative words, four-side symmetry |
| D1 identity, last row and column | Q2 | resolved |
| D2 relative motion in the config's Q format | Q3 | resolved |
| D3 frx + fry = 16, the 2^16 weight | Q4 | open: its encoding in the 16-bit field |
| D4 grid ties (+-0.5/256 -> +1 / 0) | Q5 | resolved; ALG off it on half_away configs |
| D6 reference ties (float to code) | Q5 | open: the tie rule |
| D5 reference format (int8) | Q6 | resolved |
| D7 output ties (37.5 -> 38, -37.5 -> -37) | Q7 | resolved; ALG off it on half_away configs |
| D8 batch (one frame per call) | Q8 | resolved |
| D9 integer store (D10 integer product) | Q9 | resolved |
| D1 padding (x = W-1+0.5 at W = 40 and 32) | Q10 | resolved |

Not modelled (the answers do not specify them, or the agreed scope excludes
them): the X / Y motion limits and how the fraction bits reach the HW
(passed through, Q3), `reference_offset`, the PCU multiplier format (Q7),
native batch and other grid sizes.

On a config the warp cannot run on (no `act_quant` entry, a warp entry
missing an input or its fxp, a per-site list of the wrong length; any
refusal, `sim_config.REFUSED`) T12 prints `T12 skipped on <config>: <why>`
(`warp_vectors.probe`). The same holds for every section: T1-T10 run on fixed
conv cases (`conv3x3_p0`, `conv1x1`, `conv3x3_p0_bias`), so a config that
holds grids only for its own cases (`npe_e4_pla`, `npe_hw_exact_in`) skips
them with the reason, and the rest runs. The last line names the skipped
sections; exit 0 when every section ran, 2 when one was skipped (the exit
codes above). Any other error, in T12 or any section, is not a skip: it
propagates with its traceback, exit 1.

## Static grids and PLA

The sim never calibrates: per-layer grids come from the config's `hw_grids`
(`e_layer_min`, `e_qa_out`, `pla_frac`, `pla_bin_bounds` / `pla_bin_scales` /
`pla_bin_biases`), looked up by `--layer` or else the case name. main_ALG hands
that entry to the lib (re-keyed to the sim's layer name), so the lib loads it
as in the framework. With the output window on and no grids the run stops
with a clear message. Make the values offline with `gen_hw_grids.py`.

`conv_prelu` / `conv_relu` / `conv_prelu_negb`: conv + PReLU (per-channel
slope) in an `nn.Sequential`, so the lib folds the activation into the PCU
(PLA, `pla_bias: "bins"`). ALG taps add `e_layer_min e_qa_out pla_frac
pla_m_pos pla_m_neg pla_bin_* win win_sat`.

HW PLA (their answer): per channel, bins split by boundaries on the
accumulator word, each with an int8 scale S_k and bias B_k: `S_k * acc + B_k`
→ `pcu_div` (round half up) → `relux`. PReLU = 2 bins at `acc = -b`. Their
emulator is still one bin (one `Cstruct` scale and bias). main_HW:
- `out` / `out_raw`: their PCU as it is, one bin (the upper one).
- `out_bins` / `hw_out_raw_bins`: **our assumption until HW emulator has
  bins** (`main_HW.bins_pcu`): pick the bin by acc vs boundary (config tie
  rule), then their `pcu` with that bin's S_k, B_k.

main.py prints HW-ALG for both, split by bin, and the PCU alone: the lib's
bins + window (`main_ALG.pcu_on`, the layer's saturation word with
`overflow_saturate`) on HW's own accumulator words vs the stand-in. `hw_vs_alg_check.py` T11 does the same on 20000 random words, the
tie case `acc == boundary` and both bias signs.

## HW-exact (M1-M8)

`--config mx_config_npe_hw_exact.json` turns on the lib's HW-exact switches
(mantissa truncate, overflow raise with the output window saturating to the
HW value `+-127 * 2^15` on the output grid (`overflow_saturate: ["out_window"]`),
out_round nearest, bias half up, 4-bit register anchored at the min block,
static shift, PLA bins). Both sides then
run from the config's grids only:
- HW `mx_type` uses the NPE register width (`in_exp_bits`), not `scale_bits`.
- HW `x_cal` / `w_cal` = `6 - e_base_a` / `6 - e_base_w` (their observer
  anchors the smallest block at shift 0; the config's bases are that block's
  exponent). Without the bases in `hw_grids`, their observers run on the input
  (tap `cal_from_config` says which).
- HW `Cstruct.shift` = `hw_grids` `static_shift`; the output decodes on
  `2^-(12 + static_shift)` = ALG's `2^e_qa_out`.
- First layer (`_in` cases): their `is_input_layer` with `cal = -log2(in_scale)`
  (POT only); weight cal from the lib's folded weight base.

Result: conv cases bit-exact (float and integer input), PLA cases bit-exact
against the bins stand-in, first layer bit-exact without bias. With a bias a
per-channel constant <= 2^-16 is left: the lib's first-layer accumulator
grid is finer than HW's, so the bias rounds on another grid.

## SE=1 weights (`w_exp_bits`)

`xblock_accum.w_exp_bits` (None = `in_exp_bits`; an int in 1..`in_exp_bits`;
needs the register on) is the width of the weight shared-exponent register;
the activations keep `in_exp_bits`. With `w_exp_bits: 1` (SE=1) every weight
block sits on code 0 or 1 above `e_base_w` = top block exponent - 1. Set, it
also means:
- Weights round once: a block below `e_base_w` re-rounds from the float
  weight at the code-0 step (`mx_fixed_point_hw.reround_low_blocks`), not
  from its MX value (two roundings, `clamp_block_exp`). The activations keep
  the two roundings (L69).
- A weight block above the top raises in eval in both `overflow` modes; with
  `in_exp_anchor: "min"` the span check raises naming `in_exp_anchor "max"`
  (weights are offline: the max anchor is the only one SE=1 can hold).
- Filters the register zeroes (non-zero, all codes 0) are counted
  (`MXConv2dHW.w_zeroed`) and logged once per layer; they output their bias.
- A layer of such a group off the HW conv path (grouped conv, grouped or
  plain convT, linear) is refused at `quant()`.

HW side: `main_HW.hw_format` keeps the activations' `mx-e4bm8`; their
quantizer runs, then `main_HW.pack_se_weight` repacks the weight into that e4
container (codes 0..1 above the config's `e_base_w`; a block below at code 0,
its mantissas truncated as their quantizer does). Refused: SE weights on
depthwise conv and on convT (`gen_hw_grids.py` writes conv grids only, L62),
and a grid without `e_base_a` / `e_base_w`.

Result (`main.py --config mx_config_npe_hw_exact_se1.json --backend python`,
2026-11-25): `conv_oc_gain` bit-exact; `conv3x3_p0_bias` not (960 of 1216
outputs, up to 1.02), and `conv_prelu` refused by the PLA grid check. Both
come from `in_exp_anchor: "max"`, not from SE=1 (the same run with e4
weights and `"max"` differs the same way): a test-input activation block
one code above the calibrated top, which the lib clamps and their quantizer
wraps; and `e_layer_min` above HW's accumulator grid `-(x_cal + w_cal)`, so
the bias and the PLA bins sit on another grid than theirs.

The max-anchor gap (co-manager 2026-11-26): the SE=1 configs are lib-exact
(the lib does what this section says); the lib (ALG) and the HW emulator
differ under `in_exp_anchor: "max"` for the two reasons above, with SE=1 or
e4 weights alike. The gap was there before SE=1 and is not made worse; it
does not touch a GPU accuracy run of the lib. Pinned by
`tests/test_sim_ops.py`: `test_se1_max_anchor_gap_is_the_wrap` (the wrapped
block, every other code equal) and `test_se1_conv3x3_p0_bias_bit_exact`
(strict xfail: red the day the gap closes). Its fixes are their own items:
L70 (raise on an activation block above the top under `"max"` with
`overflow: "raise"`), L71 (opt-in: pin `e_layer_min` to HW's accumulator
grid under `"max"`).

Decision (owner 2026-11-25): SE=1 weights are tested first, on today's
behaviour. The per-OC free scale (an int8 multiplier per output channel in
the PCU, one shift per tensor) is deferred, not rejected: measured on a
BN-folded resnet18 proxy (L68), weight SQNR SE=1 per tensor 31.8 dB, SE=1 +
per-OC scale 40.8 dB, MX e4 40.8 dB, INT8 per-OC 37.8 dB. Rejected for now:
plain INT8 per-OC weights (deferred by the owner 2026-11-10; 3 dB under
SE=1 + per-OC scale), a per-OC shift (QA Q3 gives one shift per tensor; it
only rescues filters below max/2^7) and an e1 HW format (their observer and
quantizer cannot make SE=1: the sim repacks their e4 container instead).

## Config

The ALG side reads a real framework `mx_config.json` (`--config`, default
`mx_config_dof.json`) and calls `MXQuantizer(save_dir).quant(model)` the same
way the training/eval code does. The file's `mx_specs` and `groups` are used
unchanged; `layers` is reduced to the one layer under test:

- `--layer NAME` copies that `layers` entry (its group, kind, inputs).
  Defaults: conv/convT use plain global `mx_specs`; warp uses the file's first
  `act_quant` entry.
- `--backend` overrides `xblock_accum.backend` and nothing else.
- Refused, with the reason, instead of run on the wrong thing: a file with
  no global `mx_specs` or no element formats in it (per-layer groups or
  auto assignment), and, for conv (and the convT HW path), a config that
  does not give the lib's HW conv on NPE blocks (`xblock_accum` mode
  `hw_fixed_point`, `act_blockify: xblock`, `weight_blockify: flatten`):
  the taps decode those blocks. Also a warp entry without its two inputs
  (ref, grid), each with an `fxp` (and, for HW, its `total_bits`), and a
  grid missing a PLA key HW's bins read: each refusal names the entry. A
  grid the lib rejects (`check_hw_grid`) stays the lib's error, a failure.
- With no CUDA, `custom_cuda` is set to False; triton already falls back to
  python on a CPU tensor.
- Warp: the case's static ref/out scales replace the file's `calibrate` (or
  frozen scale) at every call site; a per-site fxp list is read by the lib's
  rule (`fixed_point/fxp_sites.py`). One forward of a fresh module runs call
  site 0. An entry with no `output` fxp is run as the lib runs it: unrounded.

To debug, start in `main_ALG.py`, set `-m <case>`, and break in the op function.
