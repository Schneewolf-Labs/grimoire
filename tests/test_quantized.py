"""Backprop through frozen FP8/FP4 modules (grimoire/quantized.py), on CPU and CUDA.

transformers' FP8 kernels are GPU-only and have no backward, so the modules here stand in
for them: same class names and parameter layout, forward computed under no_grad (so
autograd can't see through it, exactly like the real kernels). Gradients are checked
against the same network built from the dequantized dense weights.
"""
import pytest
import torch
from torch import nn

import grimoire.quantized as q
from grimoire.quantized import dequantize, enable_quantized_backward, fix_lora_dtypes

FP8 = getattr(torch, "float8_e4m3fn", None)
pytestmark = pytest.mark.skipif(FP8 is None, reason="torch without float8")
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def has_triton():
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def quantize_fp8(w, block=(4, 4)):
    rows, cols = w.shape
    br, bc = block
    blocks = w.reshape(rows // br, br, cols // bc, bc)
    scale = blocks.abs().amax(dim=(1, 3)) / 448.0 + 1e-8
    q = (blocks / scale[:, None, :, None]).reshape(rows, cols).to(FP8)
    return q, scale.float()


def quantize_fp4(w, group=8):
    """Nearest e2m1 per value, one power-of-two scale per `group` inputs, two nibbles per byte."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    scale = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1) / 6.0 + 1e-12)))
    x = g / scale[..., None]
    idx = (x.abs()[..., None] - lut).abs().argmin(-1) + 8 * (x < 0)
    idx = idx.reshape(rows, cols).to(torch.uint8)
    packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).view(torch.int8)
    return packed, scale.float()


class FP8Linear(nn.Linear):
    def __init__(self, w, block=(4, 4)):
        super().__init__(w.shape[1], w.shape[0], bias=False)
        q, s = quantize_fp8(w, block)
        self.weight = nn.Parameter(q, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(s, requires_grad=False)

    def forward(self, x):
        with torch.no_grad():                       # the real kernel has no autograd
            return x @ dequantize(self.weight, self.weight_scale_inv, x.dtype).T


class FP8GroupedLinear(FP8Linear):
    def __init__(self, w, n_groups):
        super().__init__(w)
        self.n_groups = n_groups

    def forward(self, x):
        with torch.no_grad():
            w = dequantize(self.weight, self.weight_scale_inv, x.dtype).view(self.n_groups, -1, x.shape[-1])
            return torch.einsum("...gi,goi->...go", x, w)


class FP8Experts(nn.Module):
    """Two FP4 experts, each a single projection; the eager loop calls `linear`."""

    def __init__(self, ws):
        super().__init__()
        packed = [quantize_fp4(w) for w in ws]
        self.proj = nn.Parameter(torch.stack([p for p, _ in packed]), requires_grad=False)
        self.proj_scale_inv = nn.Parameter(torch.stack([s for _, s in packed]), requires_grad=False)

    def linear(self, input, weight, weight_scale_inv, activation_scale=None):
        with torch.no_grad():
            return input @ dequantize(weight, weight_scale_inv, input.dtype).T

    def forward(self, x):
        return sum(self.linear(x, self.proj[i], self.proj_scale_inv[i]) for i in range(self.proj.shape[0]))


def test_fp4_dequant_matches_transformers():
    tr = pytest.importorskip("transformers.integrations.finegrained_fp8")
    import inspect
    fn = getattr(getattr(tr, "Fp8Dequantize", None), "_dequantize_one", None)
    if fn is None or "output_dtype" not in inspect.signature(fn).parameters:
        pytest.skip("transformers without FP4-aware Fp8Dequantize (5.20+)")
    w = torch.randn(4, 16)
    packed, scale = quantize_fp4(w)
    ours = dequantize(packed, scale, torch.float32)
    theirs = tr.Fp8Dequantize(None)._dequantize_one(packed, scale, output_dtype=torch.float32)
    assert torch.equal(ours, theirs)
    assert (ours - w).abs().max() < w.abs().max() * 0.35        # quantized, but the same matrix


def test_activation_grads_match_dense_reference():
    torch.manual_seed(0)
    w1, wg, we = torch.randn(8, 8), torch.randn(8, 4), [torch.randn(8, 8), torch.randn(8, 8)]
    lin, grp, exp = FP8Linear(w1), FP8GroupedLinear(wg, n_groups=2), FP8Experts(we)
    x = torch.randn(3, 8, requires_grad=True)

    def run(x):
        h = lin(x)                                   # (3, 8)
        h = grp(h.view(3, 2, 4)).reshape(3, 8)       # two groups of 4 -> 4
        return exp(h).pow(2).sum()

    with pytest.raises(RuntimeError):                # kernels are opaque to autograd
        run(x).backward()

    assert enable_quantized_backward(nn.ModuleList([lin, grp, exp])) == 3
    run(x).backward()

    d1 = dequantize(lin.weight, lin.weight_scale_inv, torch.float32)
    dg = dequantize(grp.weight, grp.weight_scale_inv, torch.float32).view(2, 4, 4)
    de = [dequantize(exp.proj[i], exp.proj_scale_inv[i], torch.float32) for i in range(2)]
    xr = x.detach().clone().requires_grad_(True)
    h = xr @ d1.T
    h = torch.einsum("bgi,goi->bgo", h.view(3, 2, 4), dg).reshape(3, 8)
    sum(h @ d.T for d in de).pow(2).sum().backward()
    assert torch.allclose(x.grad, xr.grad, atol=1e-4, rtol=1e-4)


def test_no_grad_path_is_untouched():
    lin = FP8Linear(torch.randn(8, 8))
    enable_quantized_backward(lin)
    with torch.no_grad():
        y = lin(torch.randn(2, 8))
    assert y.shape == (2, 8) and not y.requires_grad


def test_lora_on_fp8_base_trains_in_bf16():
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = FP8Linear(torch.randn(8, 8))

        def forward(self, x):
            return self.proj(x)

    net = Net()
    enable_quantized_backward(net)
    model = peft.get_peft_model(net, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
    fixed = fix_lora_dtypes(model)           # 1 on peft versions that cast adapters to FP8, 0 on newer ones
    layer = model.base_model.model.proj
    dtype = layer.lora_A["default"].weight.dtype
    assert dtype in (torch.bfloat16, torch.float32) and (fixed == 0 or dtype == torch.bfloat16)
    assert layer.lora_A["default"].weight.abs().sum() > 0 and layer.lora_B["default"].weight.abs().sum() == 0
    model(torch.randn(4, 8, dtype=dtype)).float().pow(2).sum().backward()
    grads = {n for n, p in model.named_parameters() if p.grad is not None}
    assert grads and all("lora_" in n for n in grads)


class FP8GatedExperts(FP8Experts):
    """transformers' fused FP4 experts layout: gate_up_proj (E, 2I, H), down_proj (E, H, I), eager loop."""

    def __init__(self, n_experts=6, hidden=8, inter=8, gate=True):
        nn.Module.__init__(self)
        self.num_experts, self.has_gate, self.block_size, self.activation_scheme = n_experts, gate, None, "dynamic"
        self.act_fn = nn.functional.silu
        up = [quantize_fp4(torch.randn((2 if gate else 1) * inter, hidden)) for _ in range(n_experts)]
        down = [quantize_fp4(torch.randn(hidden, inter)) for _ in range(n_experts)]
        name = "gate_up_proj" if gate else "up_proj"
        setattr(self, name, nn.Parameter(torch.stack([p for p, _ in up]), requires_grad=False))
        setattr(self, name + "_scale_inv", nn.Parameter(torch.stack([s for _, s in up]), requires_grad=False))
        self.down_proj = nn.Parameter(torch.stack([p for p, _ in down]), requires_grad=False)
        self.down_proj_scale_inv = nn.Parameter(torch.stack([s for _, s in down]), requires_grad=False)

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def linear(self, input, weight, weight_scale_inv, activation_scale=None):
        with torch.no_grad():
            return input @ dequantize(weight, weight_scale_inv, input.dtype).T

    def up(self, e):
        name = "gate_up_proj" if self.has_gate else "up_proj"
        return getattr(self, name)[e], getattr(self, name + "_scale_inv")[e]

    def act(self, h):
        return self._apply_gate(h) if self.has_gate else self.act_fn(h)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            tok, pos = torch.where(top_k_index == e)
            if len(tok) == 0:
                continue
            h = self.act(self.linear(hidden_states[tok], *self.up(e)))
            h = self.linear(h, self.down_proj[e], self.down_proj_scale_inv[e])
            out.index_add_(0, tok, h * top_k_weights[tok, pos, None])
        return out

    def dense(self, x, top_k_index, top_k_weights):
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            tok, pos = torch.where(top_k_index == e)
            gu = dequantize(*self.up(e), x.dtype)
            dn = dequantize(self.down_proj[e], self.down_proj_scale_inv[e], x.dtype)
            out = out.index_add(0, tok, (self.act(x[tok] @ gu.T) @ dn.T) * top_k_weights[tok, pos, None])
        return out


def fake_grouped_mm(a, b, offs):
    """torch._grouped_mm semantics (2D a, 3D b, int32 cumulative row offsets) as a per-group loop."""
    assert offs.dtype == torch.int32 and offs.device == a.device and len(offs) == b.shape[0]
    bounds = [0] + offs.tolist()
    return torch.cat([a[lo:hi] @ b[i] for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]))])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate", [True, False])
@pytest.mark.parametrize("chunk", [1, 2, 32])                     # one expert per chunk, chunks with gaps, one chunk
@pytest.mark.parametrize("grouped_mm", ["torch", "fake"])
def test_grouped_experts_match_eager_and_dense_grads(monkeypatch, device, gate, chunk, grouped_mm):
    if grouped_mm == "fake":
        if device == "cpu":
            pytest.skip("the grouped_mm branch is CUDA-only")
        monkeypatch.setattr(torch, "_grouped_mm", fake_grouped_mm, raising=False)
    monkeypatch.setattr(q, "_EXPERT_CHUNK", chunk)
    monkeypatch.setitem(q._state, "kernel", False)              # no hub kernel download: dequant + grouped matmul
    monkeypatch.setitem(q._state, "grouped_mm", True)
    built = []

    class CountingSchedule(q._ExpertSchedule):
        @property
        def chunks(self):
            if self._chunks is None:
                built.append(len(self.counts))
            return super().chunks

    monkeypatch.setattr(q, "_ExpertSchedule", CountingSchedule)
    torch.manual_seed(0)
    exp = FP8GatedExperts(gate=gate).to(device)
    x = torch.randn(5, 8, device=device)
    idx = torch.tensor([[0, 2], [2, 4], [4, 0], [0, 2], [5, 2]], device=device)   # experts 1 and 3 never hit
    wts = torch.softmax(torch.randn(5, 2, device=device), -1)

    with torch.no_grad():
        eager = exp(x, idx, wts)
    assert enable_quantized_backward(exp) == 1
    xg, wg = x.clone().requires_grad_(True), wts.clone().requires_grad_(True)
    grouped = exp(xg, idx, wg)
    torch.testing.assert_close(grouped, eager, atol=1e-5, rtol=1e-4)

    grouped.pow(2).sum().backward()
    assert built == [6]                                          # one schedule, shared by 2 forwards + 2 backwards
    xr, wr = x.clone().requires_grad_(True), wts.clone().requires_grad_(True)
    exp.dense(xr, idx, wr).pow(2).sum().backward()
    torch.testing.assert_close(xg.grad, xr.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(wg.grad, wr.grad, atol=1e-4, rtol=1e-4)

    with torch.no_grad():
        torch.testing.assert_close(exp(x, idx, wts), eager, atol=1e-5, rtol=1e-4)


def test_grouped_dense_standalone_matches_per_expert_matmul():
    torch.manual_seed(0)
    weight, scale = quantize_fp4(torch.randn(4 * 6, 16))
    weight, scale = weight.view(4, 6, 8), scale.view(4, 6, 2)
    counts = [2, 0, 3, 1]
    x = torch.randn(sum(counts), 16)
    out = q._grouped_dense(x, weight, scale, counts, transpose=True)
    dense = dequantize(weight, scale, torch.float32)
    rows = torch.repeat_interleave(torch.arange(4), torch.tensor(counts))
    torch.testing.assert_close(out, torch.einsum("ni,noi->no", x, dense[rows]))


def reference_dequant(weight, scale, dtype):
    """Dense float32 decode + per-element block scale, from first principles, on CPU."""
    if weight.dtype in (torch.int8, torch.uint8):
        u8 = weight.cpu().view(torch.uint8).long()
        vals = torch.tensor(E2M1)[torch.stack([u8 & 0xF, u8 >> 4], dim=-1).flatten(-2)]
    else:
        vals = weight.cpu().float()
    rows, cols = vals.shape[-2:]
    s = scale.cpu().float()
    s = s.repeat_interleave(rows // s.shape[-2], dim=-2).repeat_interleave(cols // s.shape[-1], dim=-1)
    return (vals * s).to(dtype)


def random_quantized(shape, wdtype, scale_grid, device, scale_dtype=torch.float32, seed=0):
    """Random bytes (every FP4 nibble / FP8 code, incl. FP8 NaN/inf) and positive block scales."""
    g = torch.Generator().manual_seed(seed)
    packed = (*shape[:-1], shape[-1] // 2) if wdtype in (torch.int8, torch.uint8) else shape
    weight = torch.randint(0, 256, packed, dtype=torch.uint8, generator=g).view(wdtype)
    scale = torch.exp2(torch.randint(-6, 6, scale_grid, generator=g).float()) * (1 + torch.rand(scale_grid, generator=g))
    return weight.to(device), scale.to(scale_dtype).to(device)


FP8_DTYPES = [d for d in (FP8, getattr(torch, "float8_e5m2", None)) if d is not None]
CASES = {                                       # weight shape (unpacked), scale grid -> block (r, c)
    "2d": ((16, 32), (4, 8)),                   # (4, 4)
    "2d-tall": ((12, 24), (4, 2)),              # (3, 12)
    "2d-narrow": ((8, 16), (8, 8)),             # (1, 2): the smallest FP4 block
    "3d": ((3, 8, 16), (3, 2, 4)),              # per-expert scales
    "3d-shared": ((2, 6, 20), (3, 5)),          # one 2D scale grid broadcast across experts
    "4d": ((2, 2, 4, 8), (2, 2, 2, 2)),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wdtype", [torch.int8, torch.uint8, *FP8_DTYPES], ids=str)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=str)
def test_dequantize_matches_reference(device, wdtype, case, dtype):
    shape, grid = CASES[case]
    weight, scale = random_quantized(shape, wdtype, grid, device)
    out = dequantize(weight, scale, dtype)
    assert out.shape == shape and out.dtype == dtype and out.device == weight.device
    torch.testing.assert_close(out.cpu(), reference_dequant(weight, scale, dtype), rtol=0, atol=0, equal_nan=True)
    if device == "cuda" and has_triton():                        # the fused kernel handled it, exactly
        fused = q._dequantize_triton(weight, scale, dtype)
        assert fused is not None
        torch.testing.assert_close(fused, out, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("triton", [True, False])
def test_dequantize_scale_dtypes(monkeypatch, device, triton):
    monkeypatch.setitem(q._state, "triton", triton)
    scale_dtypes = [torch.float32, torch.bfloat16, torch.float16]
    if hasattr(torch, "float8_e8m0fnu"):                         # UE8M0, as DeepSeek-V4's FP4 experts ship
        scale_dtypes.append(torch.float8_e8m0fnu)
    for sd in scale_dtypes:
        for wdtype in (torch.int8, FP8):
            weight, scale = random_quantized((2, 8, 64), wdtype, (2, 8, 2), device, scale_dtype=sd)
            torch.testing.assert_close(dequantize(weight, scale).cpu(), reference_dequant(weight, scale, torch.bfloat16),
                                       rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
def test_dequantize_fallbacks_and_errors(device):
    # FP4 with an odd block width: two nibbles of a byte straddle scales, so the kernel declines.
    weight, scale = random_quantized((6, 12), torch.int8, (2, 4), device)
    assert q._dequantize_triton(weight, scale, torch.bfloat16) is None
    torch.testing.assert_close(dequantize(weight, scale).cpu(), reference_dequant(weight, scale, torch.bfloat16))

    # 1D (per-column) and scalar scales.
    for s in (torch.rand(12, device=device), torch.tensor(0.5, device=device)):
        assert q._dequantize_triton(weight, s, torch.float32) is None
        expected = reference_dequant(weight, torch.ones(1, 1), torch.float32) * s.cpu()
        torch.testing.assert_close(dequantize(weight, s, torch.float32).cpu(), expected, rtol=0, atol=0)

    # Non-contiguous FP8 and a float32 weight: decoded correctly, input never scaled in place.
    w8, s8 = random_quantized((8, 16), FP8, (2, 4), device)
    torch.testing.assert_close(dequantize(w8.t(), s8.t(), torch.float32).cpu(),
                               reference_dequant(w8.t().contiguous(), s8.t(), torch.float32), equal_nan=True)
    wf = torch.randn(4, 8, device=device)
    before = wf.clone()
    dequantize(wf, torch.full((2, 2), 3.0, device=device), torch.float32)
    assert torch.equal(wf, before)

    # Grid that doesn't divide the weight.
    with pytest.raises(ValueError, match="not divisible"):
        dequantize(*random_quantized((6, 12), torch.int8, (4, 4), device))
    with pytest.raises(ValueError, match="not divisible"):
        dequantize(*random_quantized((8, 12), FP8, (3, 4), device))

    # Empty expert selection (e.g. index_select of no experts).
    w0, s0 = random_quantized((0, 8, 16), torch.int8, (0, 2, 2), device)
    assert dequantize(w0, s0).shape == (0, 8, 16)


@CUDA
def test_dequantize_without_triton_matches_fused(monkeypatch):
    weight, scale = random_quantized((4, 32, 64), torch.int8, (4, 32, 2), "cuda")
    fused = dequantize(weight, scale)
    monkeypatch.setitem(q._state, "triton", False)
    torch.testing.assert_close(dequantize(weight, scale), fused, rtol=0, atol=0)
