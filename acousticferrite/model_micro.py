"""
AcousticLeakNet-Micro -- a reduction of AcousticLeakNet that Ferrite can run.

The reference model (AcousticLeakNet, SJWP_Research) is a dual-sensor 1-D CNN
with a cross-channel attention stage and three task heads. It cannot be
lowered to FEMD as written, for three reasons that are structural rather than
cosmetic:

  1. FEMD stores exactly one graph input and one graph output --
     ``fe_model_save(f, g, plan, in_tidx, out_tidx)``. The reference takes
     ``(signal, scalars)`` and returns ``(det, pos, sev)``.
  2. Ferrite has no Concat, Slice, ReduceMean, ReduceMax, GlobalAveragePool,
     Unsqueeze or Softplus. The reference uses all seven.
  3. At the reference width (base_channels=64, signal_length=8000) the first
     six blocks each hold ~256,000 activation elements, because stride-2
     downsampling and channel doubling cancel exactly. Peak INT8 working set
     lands near 500-750 KB against roughly 290 KB of usable DRAM on an
     ESP32-WROOM-32.

Each reduction below is a response to one of those, and each costs something.
They are written down so the cost is auditable rather than implied.

  * **Both sensors enter as a 2-channel convolution** instead of being split
    with ``signal[:, 0:1, :]`` and pushed through a shared encoder twice.
    Removes Slice and halves encoder work. Costs the shared-weight prior --
    the stem must now learn per-sensor filters rather than being handed the
    fact that both sensors are the same instrument.
  * **No cross-channel attention.** Removes Concat, GlobalAveragePool,
    Unsqueeze and the LayerNorm. This is the largest loss: the attention
    stage is where the reference claims to learn a TDOA-equivalent
    representation, and TDOA is the cue localisation depends on. Expect
    position accuracy to degrade more than detection.
  * **No pooling layer at all.** The encoder's stride-2 schedule is continued
    until the temporal axis reaches length 1, and the collapse that global
    average pooling would have done is done by strided convolution instead.
    This is not the design anyone would choose; it is forced. Ferrite's
    pooling kernels are 2-D only -- ``importer/onnx.c`` maps a 1-element
    ``kernel_shape`` to ``kh = kw = ints[0]``, so ``AvgPool1d(125)`` is
    imported as a 125x125 two-dimensional pool and the graph fails to load.
    ``Conv`` does have a real 1-D path (``conv1d.pad``/``conv1d.stride`` off
    ``ints[0]``), so convolution is the only spatial operator available to a
    1-D network here. The reference also concatenated a max-pool branch onto
    the average-pool branch; that needed Concat, so it is gone regardless.
    Cost: three extra convolutions, ~61k parameters, and the loss of global
    average pooling's translation invariance -- the network can now tell
    *where* in the window a feature fired, which for leak detection is
    plausibly useful and for robustness plausibly harmful.
  * **One head emitting three raw values** rather than three heads. The
    ``Sigmoid`` on position and ``Softplus`` on severity are applied on the
    host after inference (see ``postprocess``), because FEMD cannot carry
    three outputs and Ferrite has no Softplus kernel.
  * **The scalar input is dropped entirely.** It fed 9 EPANET-derived physics
    values (pipe geometry, material, demand) into the bottleneck. A device
    sitting on a pipe does not have them. Removing it is a fidelity fix as
    much as a port constraint -- the reference's reported accuracy is partly
    conditioned on metadata no deployment can supply.
  * **base_channels 64 -> 16, signal_length 8000 -> 2000.** Width and length
    are the two levers on the activation peak; 16x on parameters and 4x on
    activations between them.

The convolution schedule -- kernels 15, 11, 9, 7, 7, 5, 5 and four stride-2
stages -- is kept from the reference so the lineage is legible.

WHAT THIS MODEL IS FOR. It is a deployable workload with the shape of a real
sensing problem, for measuring a runtime against. It is not a validated leak
detector, and neither is the model it derives from: that one scores AUROC
0.501 on real Mendeley accelerometer data with a 99.7% false-alarm rate on
no-leak windows. Do not report this network's outputs as detections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


#: Largest non-overlapping window a single collapse stage may consume. Wider
#: windows cost parameters linearly (kernel * C_in * C_out) while saving at
#: most one stage, so small factors are preferred.
MAX_COLLAPSE_FACTOR = 8


def _collapse_factors(length):
    """Factor `length` into per-stage window sizes, each <= MAX_COLLAPSE_FACTOR.

    Returns the list of kernel(==stride) sizes that take `length` to 1 by
    non-overlapping convolution. For the default 2000-sample window this is
    125 -> [5, 5, 5], because 125 = 5**3 exactly.

    A length with a prime factor larger than the cap cannot be collapsed
    exactly this way, and is rejected rather than silently truncated -- a
    convolution that drops a remainder would discard the tail of every
    window, which is the kind of quiet wrongness that survives to a poster.
    """
    factors = []
    remaining = length
    while remaining > 1:
        for f in range(2, MAX_COLLAPSE_FACTOR + 1):
            if remaining % f == 0:
                factors.append(f)
                remaining //= f
                break
        else:
            raise ValueError(
                f"cannot collapse length {length} to 1 with non-overlapping "
                f"windows of at most {MAX_COLLAPSE_FACTOR}: stuck at "
                f"{remaining}, which has no factor in [2, "
                f"{MAX_COLLAPSE_FACTOR}]. Choose a signal_length whose "
                f"sixteenth part factors into small primes (2000 -> 125 = 5^3).")
    return factors


class ConvBlock(nn.Module):
    """Conv1d -> BatchNorm -> GELU, with an optional identity residual.

    The reference's block carried a 1x1 projection and an adaptive-avg-pool
    fallback for shape mismatches on the residual path. Neither is here:
    residual blocks are configured stride-1 and channel-preserving, so the
    skip is a true identity and the ONNX graph gets a plain ``Add``. The
    projection would have been fine (a 1x1 Conv), but the adaptive pool would
    have exported as GlobalAveragePool and been rejected.
    """

    def __init__(self, in_ch, out_ch, kernel, stride=1, residual=False,
                 padding=None):
        super().__init__()
        if residual and (in_ch != out_ch or stride != 1):
            raise ValueError(
                "residual blocks must preserve shape: got "
                f"{in_ch}->{out_ch} stride={stride}")
        if padding is None:
            padding = (kernel - 1) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.residual = residual

    def forward(self, x):
        out = self.act(self.bn(self.conv(x)))
        return out + x if self.residual else out


class AcousticLeakNetMicro(nn.Module):
    """Dual-sensor 1-D CNN, reduced to ops Ferrite can execute.

    Input:  (B, 2, signal_length) -- both sensor channels.
    Output: (B, 3) raw -- [det_logit, pos_raw, sev_raw]. Squash with
            ``postprocess`` (or its four-line C equivalent) on the host.
    """

    def __init__(self, signal_length=2000, in_ch=2, base=16, head_dim=128,
                 dropout=0.3, residual=False):
        """
        residual: add identity skip connections around the shape-preserving
            blocks, as the reference does. DEFAULT FALSE, because Ferrite
            cannot execute them. ``runtime/kernels.c`` maps ONNX ``Add`` to
            ``ex_bias_add`` -> ``fe_bias_add``, which is a bias broadcast:
            it takes ``cols = in->shape[ndim-1]`` and requires
            ``bias->shape[0] == cols``. For a residual Add of two
            ``(1, 16, 1000)`` tensors that tests ``1 == 1000`` and returns
            FE_ERR_SHAPE, so the graph loads, compiles to FEMD, and then
            fails at the first skip connection with "node
            '/encoder/encoder.1/Add' failed with 2".

            ``ops/elementwise.c`` already has a general ``fe_add``, so the
            fix is a dispatch in ``ex_bias_add`` on whether the operands have
            equal shape. It changes no file format and invalidates no
            existing measurement. Until it lands, leave this False.
        """
        super().__init__()
        C = base
        self.signal_length = signal_length
        self.residual = residual

        enc_channels = C * 4
        if signal_length % 16 != 0:
            raise ValueError(
                f"signal_length must be divisible by 16, got {signal_length}")

        # The schedule inherited from the reference: kernels 15, 11, 9, 7, 7,
        # 5, 5 with four stride-2 stages, taking T to T/16.
        r = residual
        blocks = [
            ConvBlock(in_ch, C,     kernel=15, stride=2),                 # T/2
            ConvBlock(C,     C,     kernel=11, residual=r),
            ConvBlock(C,     C * 2, kernel=9,  stride=2),                 # T/4
            ConvBlock(C * 2, C * 2, kernel=7,  residual=r),
            ConvBlock(C * 2, C * 4, kernel=7,  stride=2),                 # T/8
            ConvBlock(C * 4, C * 4, kernel=5,  residual=r),
            ConvBlock(C * 4, C * 4, kernel=5,  stride=2),                 # T/16
        ]

        # The tail stands in for the global average pool Ferrite cannot
        # import. Each stage is a NON-OVERLAPPING convolution -- kernel ==
        # stride, no padding -- so it consumes a whole window and emits one
        # position, which is structurally what a pooling layer does, with
        # learned weights instead of a fixed average.
        #
        # Using kernel == stride rather than stride-2 halving matters a lot:
        # collapsing 125 -> 1 takes three stages this way against seven by
        # halving, and the tail is the single largest block of parameters in
        # the model. Halving cost 143k parameters; this costs 61k.
        length = signal_length // 16
        self.tail_factors = _collapse_factors(length)
        for f in self.tail_factors:
            blocks.append(ConvBlock(enc_channels, enc_channels,
                                    kernel=f, stride=f, padding=0))
        self.tail_stages = len(self.tail_factors)

        self.encoder = nn.Sequential(*blocks)
        self.flatten = nn.Flatten()

        self.head = nn.Sequential(
            nn.Linear(enc_channels, head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 3),   # det_logit, pos_raw, sev_raw
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, signal):
        x = self.encoder(signal)
        x = self.flatten(x)
        return self.head(x)


def postprocess(raw):
    """Apply the activations that were lifted out of the graph.

    Mirrors the reference's head nonlinearities: Sigmoid on position so it
    lands in [0, 1], Softplus on severity so flow rate stays positive. The
    detection logit is returned as a probability for convenience.

    The C equivalent, for the firmware::

        float det = 1.0f / (1.0f + expf(-raw[0]));
        float pos = 1.0f / (1.0f + expf(-raw[1]));
        float sev = log1pf(expf(raw[2]));
    """
    return {
        "det_prob": torch.sigmoid(raw[..., 0]),
        "pos": torch.sigmoid(raw[..., 1]),
        "sev": F.softplus(raw[..., 2]),
    }


def parameter_report(model):
    """Per-stage parameter counts and the total."""
    rows = [(name, sum(p.numel() for p in mod.parameters()))
            for name, mod in (("encoder", model.encoder), ("head", model.head))]
    total = sum(p.numel() for p in model.parameters())
    return rows, total


def activation_report(model):
    """Element count of every intermediate feature map, largest first.

    This is the quantity the Ferrite planner bounds. Printing it here lets the
    Python-side estimate be compared against what ``ferrite-compile`` reports,
    which is the whole point of the exercise.
    """
    sizes = []
    x = torch.zeros(1, 2, model.signal_length)
    with torch.no_grad():
        for i, block in enumerate(model.encoder):
            x = block(x)
            tag = ("tail" if i >= len(model.encoder) - model.tail_stages
                   else "enc")
            sizes.append((f"{tag}[{i}]", tuple(x.shape), x.numel()))
    return sizes


if __name__ == "__main__":
    m = AcousticLeakNetMicro().eval()
    rows, total = parameter_report(m)
    print("parameters")
    for name, n in rows:
        print(f"  {name:12s} {n:>9,}")
    print(f"  {'TOTAL':12s} {total:>9,}   "
          f"INT8 {total / 1024:.1f} KB   FP32 {total * 4 / 1024:.1f} KB")

    print("\nactivations (per tensor, INT8 bytes == elements)")
    acts = activation_report(m)
    for name, shape, n in acts:
        print(f"  {name:12s} {str(shape):>16s} {n:>9,}")
    print(f"  {'PEAK':12s} {'':>16s} {max(a[2] for a in acts):>9,}")

    with torch.no_grad():
        y = m(torch.randn(1, 2, 2000))
    post = postprocess(y[0])
    print(f"\noutput {tuple(y.shape)}")
    for k, v in post.items():
        print(f"  {k:10s} {v.item():.4f}")
