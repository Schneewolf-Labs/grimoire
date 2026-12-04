"""LoRA on frozen FP8/FP4 block-quantized weights (transformers' fine-grained FP8 modules).

Checkpoints like DeepSeek-V4 ship their linears as FP8 (e4m3, 128x128 block scales) and
their routed experts as FP4 (e2m1 packed two per int8, one UE8M0 scale per 32 inputs).
transformers loads them into ``FP8Linear`` / ``FP8GroupedLinear`` / ``FP8Experts``, whose
Triton/DeepGEMM kernels have no backward, and marks the quantizer untrainable. The only
alternative was dequantizing the whole model to bf16 (~4x the memory for FP4 experts).

LoRA never needs gradients for the frozen weights, only for the activations flowing
through them: dx = dy @ W. So each quantized matmul is wrapped in an autograd function
whose forward is the original kernel and whose backward dequantizes W (one matrix at a
time, transiently) and computes dx in the gradient's dtype. Memory stays at the quantized
size; the backward costs one dequant per weight per step.

Routed experts get a grouped path instead of transformers' eager per-expert loop (a few
hundred small kernel launches per layer, three times per step under checkpointing): pairs
are sorted by expert, the forward is one fused grouped matmul per projection, and the
backward dequantizes ``_EXPERT_CHUNK`` experts at a time and runs one grouped bf16 matmul
per chunk.

PEFT also casts each adapter to its base layer's dtype when the base is floating point,
and float8 counts, so LoRA weights on an FP8 linear would be created in FP8.
``fix_lora_dtypes`` moves them back to bf16 and re-initializes them.
"""

from __future__ import annotations

import itertools
import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_QUANT_LINEARS = ("FP8Linear",)
_QUANT_GROUPED = ("FP8GroupedLinear",)
_QUANT_EXPERTS = ("FP8Experts",)
_EXPERT_CHUNK = 32           # experts dequantized together in the grouped path (~1.6 GB bf16 on DSV4-Flash)
_state = {"kernel": True, "grouped_mm": True, "triton": True}
_FP8_WEIGHTS = tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n))
_LUTS: dict = {}                 # (kind, dtype, device) -> float32 decode table
_KERNELS: dict = {}              # "triton" -> compiled dequant kernels, or None without triton
tl = None                        # triton.language, bound by _triton_kernels() (triton is optional)


def _fp8_dtypes() -> tuple:
    return tuple(getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu")
                 if hasattr(torch, n))


def is_quantized_weight(w: torch.Tensor) -> bool:
    return w.element_size() == 1


def _lut(kind: str, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Cached float32 decode tables: ``fp4`` (16 codes), ``fp4_byte`` (256 bytes x 2 nibbles), ``fp8`` (256 bytes)."""
    key = (kind, dtype, device)
    if key not in _LUTS:
        if kind == "fp4":
            lut = torch.tensor(_FP4_E2M1, dtype=torch.float32, device=device)
        elif kind == "fp4_byte":
            b = torch.arange(256, device=device)
            lut = _lut("fp4", device)[torch.stack([b & 0xF, b >> 4], dim=-1)]
        else:
            lut = torch.arange(256, dtype=torch.uint8, device=device).view(dtype).to(torch.float32)
        _LUTS[key] = lut.contiguous()
    return _LUTS[key]


def _triton_kernels():
    """The fused dequant kernels, compiled lazily; ``None`` when triton isn't installed."""
    global tl                    # module-level: triton resolves kernel annotations through the module globals
    if "triton" not in _KERNELS:
        try:
            import triton
            import triton.language as tl
        except ImportError:
            _KERNELS["triton"] = None
            return None

        @triton.jit
        def fp4_kernel(w_ptr, s_ptr, lut_ptr, out_ptr, n, rows, cols_p, block_r, block_c, s_cols, s_batch,
                       BLOCK: tl.constexpr):
            # One packed byte -> two adjacent outputs; block_c is even, so both share one scale.
            p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = p < n
            byte = tl.load(w_ptr + p, mask=m, other=0).to(tl.int32)
            row = p // cols_p
            batch, r = row // rows, row % rows
            s = tl.load(s_ptr + batch * s_batch + (r // block_r) * s_cols + (2 * (p % cols_p)) // block_c, mask=m)
            lo = tl.load(lut_ptr + (byte & 0xF), mask=m) * s
            hi = tl.load(lut_ptr + (byte >> 4), mask=m) * s
            tl.store(out_ptr + 2 * p, lo.to(out_ptr.dtype.element_ty), mask=m)
            tl.store(out_ptr + 2 * p + 1, hi.to(out_ptr.dtype.element_ty), mask=m)

        @triton.jit
        def fp8_kernel(w_ptr, s_ptr, lut_ptr, out_ptr, n, rows, cols, block_r, block_c, s_cols, s_batch,
                       BLOCK: tl.constexpr):
            # Bytes decoded through a LUT: native fp8 loads don't compile on Ampere.
            p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = p < n
            byte = tl.load(w_ptr + p, mask=m, other=0).to(tl.int32)
            row = p // cols
            batch, r = row // rows, row % rows
            s = tl.load(s_ptr + batch * s_batch + (r // block_r) * s_cols + (p % cols) // block_c, mask=m)
            v = tl.load(lut_ptr + byte, mask=m) * s
            tl.store(out_ptr + p, v.to(out_ptr.dtype.element_ty), mask=m)

        _KERNELS["triton"] = (triton.cdiv, fp4_kernel, fp8_kernel)
    return _KERNELS["triton"]


def _dequantize_triton(weight, scale, dtype):
    """Fused CUDA dequant of a 2D+ weight with a 2D+ block scale grid, or ``None`` if unsupported."""
    fp4 = weight.dtype in (torch.int8, torch.uint8)
    if not (_state["triton"] and weight.is_cuda and scale.device == weight.device
            and (fp4 or weight.dtype in _FP8_WEIGHTS) and weight.dim() >= 2 and scale.dim() >= 2
            and dtype in (torch.bfloat16, torch.float16, torch.float32)
            and scale.shape[:-2] in (weight.shape[:-2], ())):
        return None
    rows, cols = weight.shape[-2], weight.shape[-1] * (2 if fp4 else 1)
    s_rows, s_cols = scale.shape[-2:]
    block_r, block_c = rows // s_rows, cols // s_cols
    if fp4 and block_c % 2:
        return None
    kernels = _triton_kernels()
    if kernels is None:
        return None
    cdiv, fp4_kernel, fp8_kernel = kernels
    w = weight.contiguous().view(torch.uint8)
    s = scale.to(torch.float32).contiguous()
    s_batch = s_rows * s_cols if scale.dim() > 2 else 0
    out = torch.empty(*weight.shape[:-1], cols, dtype=dtype, device=weight.device)
    n = w.numel()
    if n == 0:
        return out
    kernel, lut = (fp4_kernel, _lut("fp4", w.device)) if fp4 else (fp8_kernel, _lut("fp8", w.device, weight.dtype))
    try:
        with torch.cuda.device(w.device):
            kernel[(cdiv(n, 1024),)](w, s, lut, out, n, rows, w.shape[-1], block_r, block_c, s_cols, s_batch,
                                     BLOCK=1024)
    except Exception as e:
        _state["triton"] = False
        logger.warning(f"Triton dequant kernel failed ({e}); using the PyTorch dequant")
        return None
    return out


def dequantize(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Block-scaled FP8 (or int8-packed FP4) weight -> dense ``dtype``.

    The block size comes from the scale grid: (rows / scale_rows, cols / scale_cols). Same
    math as transformers' ``Fp8Dequantize`` so forward and backward agree. On CUDA with
    triton installed this is one fused kernel; otherwise a float32 PyTorch decode.
    """
    fp4 = weight.dtype == torch.int8 or weight.dtype == torch.uint8
    if scale.dim() >= 2 and weight.dim() >= 2:
        rows, cols = weight.shape[-2], weight.shape[-1] * (2 if fp4 else 1)
        s_rows, s_cols = scale.shape[-2:]
        if rows % s_rows or cols % s_cols:
            raise ValueError(f"weight {(*weight.shape[:-1], cols)} not divisible by scale grid {tuple(scale.shape)}")
        out = _dequantize_triton(weight, scale, dtype)
        if out is not None:
            return out
    if fp4:
        u8 = weight.contiguous().view(torch.uint8)
        w = F.embedding(u8.to(torch.int32), _lut("fp4_byte", weight.device))
        w = w.reshape(*weight.shape[:-1], 2 * weight.shape[-1])
    else:
        # A fresh contiguous buffer: it is scaled in place below.
        w = weight.to(torch.float32, memory_format=torch.contiguous_format, copy=True)
    rows, cols = w.shape[-2:]
    if scale.dim() < 2:
        s = scale.to(torch.float32)
        return (w.mul_(s) if torch.broadcast_shapes(w.shape, s.shape) == w.shape else w * s).to(dtype)
    s_rows, s_cols = scale.shape[-2:]
    s = scale.to(torch.float32)
    q = w.view(-1, s_rows, rows // s_rows, s_cols, cols // s_cols)
    q.mul_(s.reshape(-1, s_rows, s_cols)[:, :, None, :, None])
    return w.to(dtype)


class _FrozenQuantLinear(torch.autograd.Function):
    """y = kernel(x); dx = dy @ dequant(W). No gradient for W (it is frozen)."""

    @staticmethod
    def forward(ctx, x, weight, scale, kernel):
        ctx.save_for_backward(weight, scale)
        with torch.no_grad():
            return kernel(x)

    @staticmethod
    def backward(ctx, grad_out):
        weight, scale = ctx.saved_tensors
        w = dequantize(weight, scale, grad_out.dtype)
        return grad_out @ w, None, None, None


class _FrozenQuantGrouped(torch.autograd.Function):
    """Block-diagonal grouped linear: x (..., g, in) -> y (..., g, out), per-group weights."""

    @staticmethod
    def forward(ctx, x, weight, scale, n_groups, kernel):
        ctx.save_for_backward(weight, scale)
        ctx.n_groups = n_groups
        with torch.no_grad():
            return kernel(x)

    @staticmethod
    def backward(ctx, grad_out):
        weight, scale = ctx.saved_tensors
        w = dequantize(weight, scale, grad_out.dtype)
        w = w.view(ctx.n_groups, -1, w.shape[-1])            # (g, out, in)
        return torch.einsum("...go,goi->...gi", grad_out, w), None, None, None, None


class _ExpertSchedule:
    """Where each hit expert's rows sit, chunked by ``_EXPERT_CHUNK``.

    Built lazily, once per MoE layer call, and shared by every projection's forward and
    backward. ``chunks`` is a list of ``(sel, offs, lo, hi, ranges)``: the chunk's expert ids,
    their int32 cumulative row counts (for ``torch._grouped_mm``; CUDA only), the chunk's row
    span, and each expert's ``(start, end)`` rows.
    """

    def __init__(self, counts, device):
        self.counts, self.device, self._chunks = counts, device, None

    @property
    def chunks(self):
        if self._chunks is None:
            counts, chunk = self.counts, _EXPERT_CHUNK
            starts = list(itertools.accumulate(counts, initial=0))
            hit = [e for e, c in enumerate(counts) if c]
            self._chunks = []
            for i in range(0, len(hit), chunk):
                idx = hit[i:i + chunk]
                sel = torch.tensor(idx, device=self.device)
                offs = None
                if self.device.type == "cuda":
                    cum = list(itertools.accumulate(counts[e] for e in idx))
                    offs = torch.tensor(cum, dtype=torch.int32, device=self.device)
                ranges = [(starts[e], starts[e] + counts[e]) for e in idx]
                self._chunks.append((sel, offs, ranges[0][0], ranges[-1][1], ranges))
        return self._chunks


def _grouped_dense(x, weight, scale, counts, transpose, schedule=None):
    """Per-expert matmul over expert-sorted rows of ``x`` against dequantized expert weights.

    ``counts[e]`` rows belong to expert ``e``. ``transpose=True``: x_e @ W_e^T (forward);
    ``False``: x_e @ W_e (input gradient). Only experts with rows are dequantized, in chunks.
    Pass ``schedule`` to reuse one ``_ExpertSchedule`` across projections.
    """
    rows = weight.shape[-2]
    cols = weight.shape[-1] * (2 if weight.dtype in (torch.int8, torch.uint8) else 1)
    out = x.new_empty(x.shape[0], rows if transpose else cols)
    if schedule is None:
        schedule = _ExpertSchedule(counts, weight.device)
    for sel, offs, lo, hi, ranges in schedule.chunks:
        w = dequantize(weight.index_select(0, sel), scale.index_select(0, sel), x.dtype)   # (c, rows, cols)
        if _state["grouped_mm"] and x.is_cuda and offs is not None and hasattr(torch, "_grouped_mm"):
            try:
                b = w.transpose(-2, -1) if transpose else w
                out[lo:hi] = torch._grouped_mm(x[lo:hi].contiguous(), b, offs=offs)
                continue
            except (RuntimeError, TypeError, NotImplementedError) as e:
                _state["grouped_mm"] = False
                logger.warning(f"torch._grouped_mm unavailable ({e}); using a per-expert loop")
        for j, (a, b) in enumerate(ranges):
            out[a:b] = x[a:b] @ (w[j].T if transpose else w[j])
    return out


class _FrozenQuantExperts(torch.autograd.Function):
    """Grouped expert projection on expert-sorted rows; dx = per-expert dy @ dequant(W_e)."""

    @staticmethod
    def forward(ctx, x, weight, scale, schedule, matmul):
        ctx.save_for_backward(weight, scale)
        ctx.schedule = schedule
        with torch.no_grad():
            return matmul(x)

    @staticmethod
    def backward(ctx, grad_out):
        weight, scale = ctx.saved_tensors
        sched = ctx.schedule
        return _grouped_dense(grad_out.contiguous(), weight, scale, sched.counts, False, sched), None, None, None, None


def _expert_matmul(module, weight, scale, schedule, counts_t):
    """Forward matmul for one expert projection: the fused FP8/FP4 kernel on GPU, else dequant."""
    dense = lambda x: _grouped_dense(x, weight, scale, schedule.counts, True, schedule)  # noqa: E731
    if not (_state["kernel"] and weight.is_cuda):
        return dense
    if torch.cuda.get_device_capability(weight.device)[0] >= 10:
        # The hub kernel's Blackwell (SM100) grouped MXFP path hits "misaligned address" on long
        # batches (seen on B200, 6k-token rows); a sticky CUDA error, so it can't be caught and
        # retried. Use dequant + grouped matmul there.
        return dense
    try:
        from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel
        kernel = load_finegrained_fp8_kernel()
    except Exception as e:
        _state["kernel"] = False
        logger.warning(f"Fine-grained FP8 kernel unavailable ({e}); experts use dequant + grouped matmul")
        return dense
    tokens_per_expert = counts_t.to(torch.int32)
    offsets = torch.cumsum(tokens_per_expert, 0, dtype=torch.int32)

    def fused(x):
        try:
            return kernel.grouped_matmul(x, weight, scale, offsets=offsets, tokens_per_expert=tokens_per_expert,
                                         block_size=getattr(module, "block_size", None))
        except Exception as e:
            _state["kernel"] = False
            logger.warning(f"Fused grouped FP8/FP4 matmul failed ({e}); experts use dequant + grouped matmul")
            return dense(x)
    return fused


def _grouped_experts_forward(module, hidden_states, top_k_index, top_k_weights):
    num_tokens, hidden = hidden_states.shape
    top_k = top_k_index.size(-1)
    expert_ids, perm = torch.sort(top_k_index.reshape(-1), stable=True)
    counts_t = torch.bincount(expert_ids, minlength=module.num_experts)
    sched = _ExpertSchedule(counts_t.tolist(), hidden_states.device)
    token_idx = perm // top_k
    x = hidden_states[token_idx]

    if module.has_gate:
        w_up, s_up = module.gate_up_proj.detach(), module.gate_up_proj_scale_inv.detach()
    else:
        w_up, s_up = module.up_proj.detach(), module.up_proj_scale_inv.detach()
    h = _FrozenQuantExperts.apply(x, w_up, s_up, sched, _expert_matmul(module, w_up, s_up, sched, counts_t))
    h = module._apply_gate(h) if module.has_gate else module.act_fn(h)
    w_dn, s_dn = module.down_proj.detach(), module.down_proj_scale_inv.detach()
    y = _FrozenQuantExperts.apply(h, w_dn, s_dn, sched, _expert_matmul(module, w_dn, s_dn, sched, counts_t))

    y = y.float() * top_k_weights.reshape(-1)[perm].float().unsqueeze(-1)
    out = torch.zeros(num_tokens, hidden, dtype=y.dtype, device=y.device).index_add(0, token_idx, y)
    return out.to(hidden_states.dtype)


def _wrap_linear(module):
    original = module.forward

    def forward(x):
        if not is_quantized_weight(module.weight) or not torch.is_grad_enabled():
            return original(x)
        return _FrozenQuantLinear.apply(x, module.weight, module.weight_scale_inv, original)

    module.forward = forward


def _wrap_grouped(module):
    original = module.forward

    def forward(x):
        if not is_quantized_weight(module.weight) or not torch.is_grad_enabled():
            return original(x)
        return _FrozenQuantGrouped.apply(x, module.weight, module.weight_scale_inv, module.n_groups, original)

    module.forward = forward


def _wrap_experts(module):
    original = module.linear

    def linear(input, weight, weight_scale_inv, activation_scale=None):
        if not is_quantized_weight(weight) or not torch.is_grad_enabled():
            return original(input, weight, weight_scale_inv, activation_scale=activation_scale)
        return _FrozenQuantLinear.apply(
            input, weight, weight_scale_inv,
            lambda t: original(t, weight, weight_scale_inv, activation_scale=activation_scale))

    module.linear = linear

    if not all(hasattr(module, a) for a in ("down_proj", "down_proj_scale_inv", "num_experts", "has_gate")):
        return
    original_forward = module.forward

    def forward(hidden_states, top_k_index, top_k_weights):
        if (not is_quantized_weight(module.down_proj) or getattr(module, "activation_scheme", "dynamic") != "dynamic"
                or getattr(module, "_is_expert_parallel", False)):
            return original_forward(hidden_states, top_k_index, top_k_weights)
        return _grouped_experts_forward(module, hidden_states, top_k_index, top_k_weights)

    module.forward = forward


def enable_quantized_backward(model: torch.nn.Module) -> int:
    """Make the frozen quantized modules of ``model`` pass activation gradients. Returns how many.

    Experts with the standard fused layout (``gate_up_proj``/``down_proj`` + scales) get
    grimoire's grouped path; anything else falls back to transformers' eager per-expert
    loop (the one that calls ``linear``), so the model's experts implementation is set to
    eager for that fallback.
    """
    count = 0
    for module in model.modules():
        if getattr(module, "_grimoire_quant_backward", False):
            continue
        names = {c.__name__ for c in type(module).__mro__}
        if names & set(_QUANT_GROUPED):
            _wrap_grouped(module)
        elif names & set(_QUANT_LINEARS):
            _wrap_linear(module)
        elif names & set(_QUANT_EXPERTS):
            _wrap_experts(module)
        else:
            continue
        module._grimoire_quant_backward = True
        count += 1
    if count:
        if hasattr(model, "set_experts_implementation"):
            try:
                model.set_experts_implementation("eager")
            except Exception as e:  # older transformers, or no experts
                logger.debug(f"set_experts_implementation('eager') failed: {e}")
        logger.info(f"Quantized backward enabled on {count} FP8/FP4 modules")
    return count


def fix_lora_dtypes(model: torch.nn.Module, dtype: torch.dtype = torch.bfloat16) -> int:
    """Move LoRA weights PEFT created in FP8 (cast to an FP8 base's dtype) to ``dtype`` and re-init."""
    fp8 = _fp8_dtypes()
    fixed = 0
    for module in model.modules():
        if not hasattr(module, "reset_lora_parameters") or not hasattr(module, "lora_A"):
            continue
        for adapter in list(module.lora_A.keys()):
            params = list(module.lora_A[adapter].parameters()) + list(module.lora_B[adapter].parameters())
            if not any(p.dtype in fp8 for p in params):
                continue
            module.lora_A[adapter].to(dtype)
            module.lora_B[adapter].to(dtype)
            cfg = (getattr(model, "peft_config", None) or {}).get(adapter)
            module.reset_lora_parameters(adapter, getattr(cfg, "init_lora_weights", True))
            fixed += 1
    if fixed:
        logger.info(f"Re-created {fixed} LoRA adapters in {dtype} (PEFT had cast them to FP8)")
    return fixed
