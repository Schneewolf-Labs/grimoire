import inspect
import logging
import weakref
from contextlib import contextmanager

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

logger = logging.getLogger(__name__)

_LN2 = -0.6931471805599453  # -ln(2)

# Tokens per chunk for the fused linear+loss path.  At 128k vocab and bf16,
# one chunk of logits is ~256 MB — the peak instead of batch*seq*vocab.
DEFAULT_FUSED_CHUNK_SIZE = 1024

# Fused-path bookkeeping, keyed by model instance (weak so we never extend
# model lifetime):  _fused_kwarg_cache memoizes the signature inspection;
# _parity_checked marks models whose first fused batch passed the runtime
# self-check; _parity_failed marks models where the fused path diverged from
# the model's own logits and must permanently fall back.
_fused_kwarg_cache = weakref.WeakKeyDictionary()
_parity_checked = weakref.WeakSet()
_parity_failed = weakref.WeakSet()
# decoder -> _CaptureState for its one persistent final-hidden-state hook
_capture_states = weakref.WeakKeyDictionary()

# Triton selective log-softmax: flipped off permanently after a runtime failure.
_state = {"triton": True}
_KERNELS: dict = {}  # "triton" -> (cdiv, next_pow2, fwd, bwd), or None without triton
tl = None            # triton.language, bound by _triton_kernels() (triton is optional)


def _grad_ckpt_target(model):
    """Peel DDP (``.module``) and torch.compile (``._orig_mod``) wrappers down to
    the module exposing the gradient-checkpointing toggles.  PEFT models expose
    them directly, so they're kept as-is."""
    m = model
    for _ in range(8):
        if isinstance(getattr(m, "_orig_mod", None), torch.nn.Module):
            m = m._orig_mod
        elif (not hasattr(m, "gradient_checkpointing_enable")
              and isinstance(getattr(m, "module", None), torch.nn.Module)):
            m = m.module
        else:
            break
    return m


@contextmanager
def _disable_grad_checkpointing(model):
    """Temporarily disable gradient checkpointing for a reference forward pass.

    Gradient checkpointing + torch.no_grad() + quantized models (bitsandbytes
    4-bit/8-bit) causes CUDA illegal memory access.  This mirrors the
    workaround in GrimoireTrainer.evaluate().
    """
    model = _grad_ckpt_target(model)
    was_enabled = getattr(model, "is_gradient_checkpointing", False)
    if was_enabled:
        model.gradient_checkpointing_disable()
    try:
        yield
    finally:
        if was_enabled:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )


def _log1mexp(x):
    """Numerically stable log(1 - exp(x)) for x <= 0.

    Uses two branches to avoid catastrophic cancellation:
    - x < -ln(2): log1p(-exp(x))   — exp(x) < 0.5, so 1-exp(x) > 0.5
    - x >= -ln(2): log(-expm1(x))  — expm1 is accurate near 0

    Computes in float32 (preserving float64) and masks each branch's input
    with a double ``torch.where`` so the inactive branch never evaluates
    ``log(0)`` (e.g. when bf16 ``exp(x)`` rounds to ``1.0`` near 0), which
    otherwise propagates ``0 * inf = NaN`` gradients through autograd.

    Matches the approach used by TRL and recommended by Machler (2012).
    """
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_f = x.to(work_dtype).clamp(max=-1e-7)
    mask = x_f < _LN2
    safe_lo = torch.where(mask, x_f, torch.full_like(x_f, -1.0))
    safe_hi = torch.where(mask, torch.full_like(x_f, -0.5), x_f)
    return torch.where(
        mask,
        torch.log1p(-torch.exp(safe_lo)),
        torch.log(-torch.expm1(safe_hi)),
    )


def _per_token_logps(shift_logits, safe_labels):
    """Compute per-token log probabilities with dtype-aware numerics.

    For float32/64, uses gather + logsumexp (fast, numerically stable).
    For bf16/fp16, falls back to F.log_softmax which internally upcasts
    to float32 — torch.logsumexp on half-precision with large vocab dims
    (e.g. 152k) can produce subtly wrong values that lead to NaN gradients
    and CUDA errors downstream.  This matches TRL's selective_log_softmax.

    Uses fully vectorized batch operations to maximize GPU utilization.
    """
    idx = safe_labels.unsqueeze(2)  # [B, seq, 1]
    if shift_logits.dtype in (torch.float32, torch.float64):
        gathered = torch.gather(shift_logits, dim=2, index=idx).squeeze(2)
        return gathered - torch.logsumexp(shift_logits, dim=-1)
    else:
        # bf16 / fp16: F.log_softmax upcasts internally for stability
        log_probs = F.log_softmax(shift_logits, dim=-1)
        return torch.gather(log_probs, dim=2, index=idx).squeeze(2)


def per_token_logps_from_logits(logits, labels, label_pad_token_id=-100):
    """Per-token log probabilities [B, seq-1] and the response-token mask.

    Values at masked positions are unspecified — always multiply by the
    returned loss mask before reducing.
    """
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]

    loss_mask = shift_labels != label_pad_token_id
    vocab_size = shift_logits.size(-1)
    safe_labels = torch.where(loss_mask, shift_labels, 0).clamp(max=vocab_size - 1)

    return _per_token_logps(shift_logits, safe_labels), loss_mask


def masked_avg_logps(per_token_logps, loss_mask):
    """Average log probability per sequence over response tokens only."""
    return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)


def get_batch_logps(logits, labels, label_pad_token_id=-100):
    """Average log probability per sequence over response tokens only.

    Shared by all loss functions that need per-sequence log probabilities
    (ORPO, DPO, SimPO, KTO, CPO, IPO, GRPO, and the reference log prob cache).
    """
    per_token_logps, loss_mask = per_token_logps_from_logits(logits, labels, label_pad_token_id)
    return masked_avg_logps(per_token_logps, loss_mask)


def _iter_wrappers(model):
    """Yield each level of the wrapper chain, outermost first, ending at the
    base model (accelerate/DDP/FSDP -> torch.compile -> PEFT -> base)."""
    m = model
    for _ in range(8):
        yield m
        if hasattr(m, "get_base_model"):  # PEFT
            m = m.get_base_model()
        elif hasattr(m, "_orig_mod"):  # torch.compile
            m = m._orig_mod
        elif hasattr(m, "module") and isinstance(getattr(m, "module"), torch.nn.Module):  # DDP / FSDP
            m = m.module
        else:
            return


def _unwrap_model(model):
    """Peel accelerate/DDP/torch.compile/PEFT wrappers to reach the base model."""
    for m in _iter_wrappers(model):
        pass
    return m


def _params_are_sharded(model, lm_head):
    """True when parameters only exist whole inside the wrapped forward.

    FSDP gathers shards via hooks on its own forward, and DeepSpeed ZeRO-3
    partitions parameters (tagged with ``ds_id``); FSDP2 shards them as
    DTensors.  In all three cases a direct ``lm_head(h)`` call outside the
    wrapper's forward would see sharded or empty weights, so the fused path
    must fall back to the full-logits path.
    """
    for wrapper in _iter_wrappers(model):
        if type(wrapper).__name__ == "FullyShardedDataParallel":
            return True
    for p in lm_head.parameters():
        if hasattr(p, "ds_id") or type(p).__name__ == "DTensor":
            return True
    return False


def _fused_logits_kwarg(model):
    """Name of the model's logits-trimming forward kwarg, or None if the
    fused linear+loss path can't be used with this model.

    The fused path needs the model to (a) expose its lm_head via
    ``get_output_embeddings()``, (b) accept ``logits_to_keep`` (or the older
    ``num_logits_to_keep``) so the forward pass skips computing full logits,
    and (c) hold unsharded parameters (no FSDP / DeepSpeed ZeRO-3).
    The result is memoized per model instance.
    """
    try:
        return _fused_kwarg_cache[model]
    except (KeyError, TypeError):
        pass
    result = _detect_fused_logits_kwarg(model)
    try:
        _fused_kwarg_cache[model] = result
    except TypeError:
        pass  # model not weak-referenceable — just re-detect next call
    return result


def _detect_fused_logits_kwarg(model):
    base = _unwrap_model(model)
    get_emb = getattr(base, "get_output_embeddings", None)
    if get_emb is None or get_emb() is None:
        return None
    if _params_are_sharded(model, get_emb()):
        return None
    try:
        params = inspect.signature(base.forward).parameters
    except (TypeError, ValueError):
        return None
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    return None


def _logit_transform(model):
    """Post-lm_head logit transform declared by the model config, or None.

    Some architectures modify logits after the lm_head projection — Gemma-2/3
    softcapping, Granite ``logits_scaling``, Cohere ``logit_scale``.  The fused
    path bypasses the model's own lm_head call, so it must replay these.
    """
    config = getattr(_unwrap_model(model), "config", None)
    if config is None:
        return None
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    softcap = getattr(config, "final_logit_softcapping", None)
    scale_mul = getattr(config, "logit_scale", None)
    scale_div = getattr(config, "logits_scaling", None)
    if softcap is None and scale_mul is None and scale_div is None:
        return None

    def transform(logits):
        if scale_mul is not None:
            logits = logits * scale_mul
        if scale_div is not None:
            logits = logits / scale_div
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    return transform


# (device type, half dtype) pairs where torch.autocast is supported, used to
# match mixed-precision training when the lm_head weights are fp32.
_AUTOCAST_OK = {
    ("cuda", torch.bfloat16),
    ("cuda", torch.float16),
    ("cpu", torch.bfloat16),
}


def _head_logits(h, lm_head, logit_transform):
    """Project hidden states through the lm_head, replaying any post-head
    transform, with the same dtype behavior as the model's own head call.

    Under mixed-precision training the hidden states are half-precision while
    the lm_head weights may be fp32 (accelerate autocast keeps master weights
    in fp32).  The model's own head call runs inside autocast and produces
    half-precision logits; replaying that here keeps numerics AND speed
    aligned — a plain upcast would run the vocab projection in fp32.
    """
    head_dtype = getattr(getattr(lm_head, "weight", None), "dtype", None)
    if head_dtype is not None and h.dtype != head_dtype:
        if (h.device.type, h.dtype) in _AUTOCAST_OK:
            with torch.autocast(device_type=h.device.type, dtype=h.dtype):
                logits = lm_head(h)
        else:
            logits = lm_head(h.to(head_dtype))
    else:
        logits = lm_head(h)
    if logit_transform is not None:
        logits = logit_transform(logits)
    return logits


def _triton_kernels():
    """Selective log-softmax kernels, compiled lazily; ``None`` when triton isn't installed."""
    global tl  # module-level: triton resolves kernel annotations through the module globals
    if "triton" not in _KERNELS:
        try:
            import triton
            import triton.language as tl
        except ImportError:
            _KERNELS["triton"] = None
            return None

        @triton.jit
        def fwd_kernel(x_ptr, t_ptr, out_ptr, lse_ptr, n_cols, stride, BLOCK: tl.constexpr):
            # Online logsumexp over the row in float32; only the target logit is kept.
            row = tl.program_id(0).to(tl.int64)
            x_row = x_ptr + row * stride
            m = tl.full([], float("-inf"), tl.float32)
            s = tl.full([], 0.0, tl.float32)
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                x = tl.load(x_row + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
                new_m = tl.maximum(m, tl.max(x, 0))
                s = s * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), 0)
                m = new_m
            lse = m + tl.log(s)
            tgt = tl.load(t_ptr + row)
            x_t = tl.load(x_row + tgt).to(tl.float32)
            tl.store(out_ptr + row, (x_t - lse).to(out_ptr.dtype.element_ty))
            tl.store(lse_ptr + row, lse)

        @triton.jit
        def bwd_kernel(x_ptr, t_ptr, g_ptr, lse_ptr, dx_ptr, n_cols, stride, dx_stride, BLOCK: tl.constexpr):
            # d_logits[c] = g * ((c == target) - softmax[c]); dx_ptr may alias x_ptr (each
            # element is read before it is written, by the same program).
            row = tl.program_id(0).to(tl.int64)
            x_row = x_ptr + row * stride
            dx_row = dx_ptr + row * dx_stride
            g = tl.load(g_ptr + row).to(tl.float32)
            lse = tl.load(lse_ptr + row)
            tgt = tl.load(t_ptr + row)
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < n_cols
                x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                d = g * ((cols == tgt).to(tl.float32) - tl.exp(x - lse))
                tl.store(dx_row + cols, d.to(dx_ptr.dtype.element_ty), mask=mask)

        _KERNELS["triton"] = (triton.cdiv, triton.next_power_of_2, fwd_kernel, bwd_kernel)
    return _KERNELS["triton"]


def _sls_block(n_cols, next_pow2):
    return min(next_pow2(n_cols), 4096)


class _SelectiveLogSoftmax(torch.autograd.Function):
    """``log_softmax(logits)[row, target[row]]`` without a [rows, vocab] log-probs tensor.

    With ``inplace`` the backward writes ``d_logits`` into the saved ``logits``
    storage — only valid when nothing else saved ``logits`` for its own backward
    (true for a bare lm_head output; false after e.g. a tanh softcap).
    """

    # Only the kernel launches sit in try blocks: autograd/checkpoint control-flow
    # exceptions (raised from save_for_backward during recompute) must propagate.

    @staticmethod
    def forward(ctx, logits, target, inplace):
        _, next_pow2, fwd_kernel, _ = _triton_kernels()
        rows, n_cols = logits.shape
        out = torch.empty(rows, dtype=logits.dtype, device=logits.device)
        lse = torch.empty(rows, dtype=torch.float32, device=logits.device)
        try:
            if rows:
                with torch.cuda.device(logits.device):
                    fwd_kernel[(rows,)](logits, target, out, lse, n_cols, logits.stride(0),
                                        BLOCK=_sls_block(n_cols, next_pow2))
        except Exception as e:
            _triton_failed(e)
            lse = torch.logsumexp(logits.float(), dim=-1)
            out = (logits.gather(1, target.unsqueeze(1)).squeeze(1).float() - lse).to(logits.dtype)
        ctx.save_for_backward(logits, target, lse)
        ctx.inplace = inplace
        return out

    @staticmethod
    def backward(ctx, grad_out):
        logits, target, lse = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        rows, n_cols = logits.shape
        g = grad_out.contiguous()
        if _state["triton"]:
            _, next_pow2, _, bwd_kernel = _triton_kernels()
            d_logits = logits if ctx.inplace else torch.empty_like(logits)
            try:
                if rows:
                    with torch.cuda.device(logits.device):
                        bwd_kernel[(rows,)](logits, target, g, lse, d_logits, n_cols, logits.stride(0),
                                            d_logits.stride(0), BLOCK=_sls_block(n_cols, next_pow2))
                return d_logits, None, None
            except Exception as e:
                _triton_failed(e)
        g = g.float().unsqueeze(1)
        d = torch.exp(logits.float() - lse.unsqueeze(1)).mul_(-g).scatter_add_(1, target.unsqueeze(1), g)
        return d.to(logits.dtype), None, None


def _triton_failed(e):
    _state["triton"] = False
    logger.warning(f"Triton selective log-softmax failed ({e}); using the PyTorch path")


def _selective_log_softmax_torch(logits, target):
    y = target.unsqueeze(1)
    if logits.dtype in (torch.float32, torch.float64):
        return (torch.gather(logits, 1, y).squeeze(1) - torch.logsumexp(logits, dim=-1))
    # bf16 / fp16: F.log_softmax upcasts internally for stability
    return torch.gather(F.log_softmax(logits, dim=-1), 1, y).squeeze(1)


def _selective_log_softmax(logits, target, inplace=False):
    """Per-row ``log_softmax(logits)[row, target[row]]`` for 2-D ``logits``.

    On CUDA with triton installed this runs a fused online-logsumexp kernel
    (float32 accumulation, output in ``logits.dtype``); otherwise — or after
    any triton failure — the PyTorch path.  ``inplace`` lets the backward reuse
    the ``logits`` storage for the gradient (see ``_SelectiveLogSoftmax``).
    """
    if (_state["triton"] and logits.is_cuda and logits.dim() == 2
            and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and _triton_kernels() is not None):
        return _SelectiveLogSoftmax.apply(logits.contiguous(), target.contiguous(), inplace)
    return _selective_log_softmax_torch(logits, target)


def fused_per_token_logps(hidden_states, lm_head, labels, label_pad_token_id=-100,
                          chunk_size=DEFAULT_FUSED_CHUNK_SIZE, logit_transform=None):
    """Per-token log probabilities computed chunk-by-chunk from final hidden
    states, without ever materializing the full [batch, seq, vocab] logits.

    Only response tokens (unmasked labels) are pushed through the lm_head —
    prompt and padding positions never get logits at all.  During training each
    chunk runs under activation checkpointing, so its logits are recomputed in
    backward instead of stored; peak logits memory is one chunk in both passes.

    Returns (per_token_logps [B, seq-1], loss_mask) matching
    ``per_token_logps_from_logits`` (masked positions are zero here), both on
    ``labels.device``.  ``hidden_states`` may live on another device (the last
    GPU of a device_map): it is never moved, only per-token scalars cross over.
    """
    shift_labels = labels[..., 1:]
    loss_mask = shift_labels != label_pad_token_id

    batch_size, seq_len = shift_labels.shape
    token_idx = loss_mask.reshape(-1).nonzero(as_tuple=True)[0]
    # Index the unshifted [B*seq, hidden] view directly: shifted position b*(seq-1)+p
    # is unshifted b*seq+p, so no [B, seq-1, hidden] slice copy is ever made.
    hidden_idx = token_idx + token_idx // max(seq_len, 1)
    flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
    sel_hidden = flat_hidden[hidden_idx.to(hidden_states.device)]
    sel_labels = shift_labels.reshape(-1)[token_idx]
    out_device = labels.device
    # In-place d_logits is only safe on a bare head output: a transform's last op may
    # have saved its output (= our logits) for backward, e.g. a terminal tanh.
    inplace = logit_transform is None

    def compute_chunk(h, y):
        logits = _head_logits(h, lm_head, logit_transform)  # [chunk, vocab] — the only logits ever created
        # Under a multi-GPU device_map the head can sit on another device than the
        # hidden states; gather there and move only the per-token values back.
        y = y.to(logits.device).clamp(max=logits.size(-1) - 1)
        return _selective_log_softmax(logits, y, inplace=inplace).to(out_device)

    needs_grad = torch.is_grad_enabled() and (
        sel_hidden.requires_grad or any(p.requires_grad for p in lm_head.parameters())
    )

    chunks = []
    for start in range(0, sel_hidden.size(0), chunk_size):
        h = sel_hidden[start:start + chunk_size]
        y = sel_labels[start:start + chunk_size]
        if needs_grad:
            chunks.append(torch.utils.checkpoint.checkpoint(compute_chunk, h, y, use_reentrant=False))
        else:
            chunks.append(compute_chunk(h, y))

    if chunks:
        values = torch.cat(chunks)
        per_token_logps = torch.zeros(batch_size * seq_len, dtype=values.dtype, device=out_device)
        per_token_logps = per_token_logps.index_put((token_idx,), values)
    else:
        per_token_logps = torch.zeros(batch_size * seq_len, dtype=hidden_states.dtype, device=out_device)
    return per_token_logps.view(batch_size, seq_len), loss_mask


def _fused_parity_ok(model_logits, hidden_states, lm_head, logit_transform):
    """One-time self-check that the fused path reconstructs the model's logits.

    The trimmed forward already computed logits for the final position from
    the true pre-head tensor with the true post-head transform.  Replaying our
    ``lm_head`` + transform on ``hidden_states[:, -1:]`` must reproduce them —
    if it doesn't, the architecture applies a transform we don't know about
    (or ``hidden_states[-1]`` isn't the tensor that feeds the head) and the
    fused path would silently train on wrong log-probs.  Reusing the same
    forward's tensors makes the check immune to dropout/NEFTune randomness
    and costs one [batch, 1, vocab] projection, once per model.
    """
    if model_logits is None:
        return True  # nothing to compare against — trust the unit-tested math
    with torch.no_grad():
        batch = hidden_states.size(0)
        expected = model_logits.reshape(batch, -1, model_logits.size(-1))[:, -1, :]
        replayed = _head_logits(hidden_states[:, -1:, :].detach(), lm_head, logit_transform)
        replayed = replayed.reshape(batch, -1)
        expected = expected.to(replayed.device)
        # Generous enough for kernel/dtype variance; a missing softcap or
        # logit scale diverges by orders of magnitude more than this.
        ok = torch.allclose(replayed.float(), expected.float(), rtol=2e-2, atol=0.5)
        if not ok:
            max_diff = (replayed.float() - expected.float()).abs().max().item()
            logger.warning(
                "Fused linear+loss self-check failed (max logit diff %.3f): the "
                "replayed lm_head does not reproduce the model's own logits — "
                "likely an undeclared post-head transform. Falling back to the "
                "full-logits path for this model.", max_diff,
            )
    return ok


def forward_per_token_logps(model, input_ids, attention_mask, labels,
                            label_pad_token_id=-100, fused=True,
                            fused_chunk_size=DEFAULT_FUSED_CHUNK_SIZE,
                            position_ids=None):
    """Model forward + per-token log probabilities [B, seq-1] and loss mask.

    When ``fused`` and the model supports it, the forward pass computes logits
    for only the final position (``logits_to_keep=1``) and per-token log-probs
    are computed chunk-by-chunk from the final hidden states — the full
    [batch, seq, vocab] logits tensor is never materialized.  Falls back to
    the standard full-logits path otherwise (unsupported forward signature,
    FSDP/ZeRO-3 sharded parameters, or a failed first-batch parity
    self-check), so it is always safe to call.
    """
    forward_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
    if position_ids is not None:
        forward_kwargs["position_ids"] = position_ids

    logits_kwarg = None
    if fused and model not in _parity_failed:
        logits_kwarg = _fused_logits_kwarg(model)
    if logits_kwarg is not None:
        decoder = _final_hidden_source(model)
        if decoder is not None:
            # Capture only the decoder's final hidden state. output_hidden_states=True
            # would keep every layer's states (several per layer on hyper-connection
            # models like DeepSeek-V4), and accelerate's mixed-precision output
            # conversion then copies all of them to fp32 — tens of GB on long rows.
            state = _capture_state(decoder)
            state.active = True
            try:
                outputs = model(**forward_kwargs, **{logits_kwarg: 1})
                # Left on the decoder's own device (the last GPU of a device_map): the
                # lm_head usually lives there too, and fused_per_token_logps moves only
                # per-token values to labels.device — never the [B, seq, hidden] tensor.
                hidden_states = state.captured
            finally:
                state.active = False
                state.captured = None  # never pin activations across calls
            if hidden_states is None:
                raise RuntimeError("fused log-probs: the decoder's forward hook did not fire")
        else:
            outputs = model(**forward_kwargs, output_hidden_states=True, **{logits_kwarg: 1})
            hidden_states = outputs.hidden_states[-1]
        lm_head = _unwrap_model(model).get_output_embeddings()
        logit_transform = _logit_transform(model)

        if model not in _parity_checked:
            if _fused_parity_ok(getattr(outputs, "logits", None), hidden_states,
                                lm_head, logit_transform):
                _add_weak(_parity_checked, model)
            else:
                _add_weak(_parity_failed, model)
                del outputs, hidden_states
                logits = model(**forward_kwargs).logits
                return per_token_logps_from_logits(logits, labels, label_pad_token_id)

        # Free the outputs tuple — with output_hidden_states=True it pins every
        # layer's hidden states, which matters in no-grad reference passes.
        del outputs
        return fused_per_token_logps(
            hidden_states, lm_head, labels, label_pad_token_id,
            chunk_size=fused_chunk_size, logit_transform=logit_transform,
        )

    logits = model(**forward_kwargs).logits
    return per_token_logps_from_logits(logits, labels, label_pad_token_id)


def _final_hidden_source(model):
    """The decoder module whose output (``last_hidden_state``) feeds the lm_head, or None."""
    base = _unwrap_model(model)
    get_decoder = getattr(base, "get_decoder", None)
    if get_decoder is None:
        return None
    try:
        decoder = get_decoder()
    except Exception:
        return None
    if not isinstance(decoder, torch.nn.Module) or decoder is base:
        return None
    return decoder


class _CaptureState:
    __slots__ = ("active", "captured")

    def __init__(self):
        self.active = False
        self.captured = None


def _capture_state(decoder):
    """The persistent final-hidden-state capture for ``decoder``, registering its
    forward hook once (re-registering per call churns ``torch.compile`` guards).
    The hook only records while ``active`` and is inert on deep copies of the
    decoder (which inherit the hook but not the registry entry)."""
    state = _capture_states.get(decoder)
    if state is None:
        state = _CaptureState()

        def _grab(module, _args, out):
            if state.active and _capture_states.get(module) is state:
                state.captured = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        decoder.register_forward_hook(_grab)
        _capture_states[decoder] = state
    return state


def _add_weak(weak_set, model):
    try:
        weak_set.add(model)
    except TypeError:
        pass  # model not weak-referenceable — the check just re-runs next call


def pad_dim1(tensor, length, value):
    """Pad a 2D tensor along dim=1 (sequence length) to the target length."""
    if tensor.size(1) >= length:
        return tensor
    return F.pad(tensor, (0, length - tensor.size(1)), value=value)


def concatenate_preference(batch, pad_token_id, label_pad_token_id=-100):
    """Concatenate chosen and rejected into a single batch, padding to equal length.

    Shared by ORPO, DPO, SimPO, CPO, and IPO loss functions.
    """
    max_len = max(batch["chosen_input_ids"].size(1), batch["rejected_input_ids"].size(1))

    input_ids = torch.cat([
        pad_dim1(batch["chosen_input_ids"], max_len, pad_token_id),
        pad_dim1(batch["rejected_input_ids"], max_len, pad_token_id),
    ], dim=0)

    attention_mask = torch.cat([
        pad_dim1(batch["chosen_attention_mask"], max_len, 0),
        pad_dim1(batch["rejected_attention_mask"], max_len, 0),
    ], dim=0)

    labels = torch.cat([
        pad_dim1(batch["chosen_labels"], max_len, label_pad_token_id),
        pad_dim1(batch["rejected_labels"], max_len, label_pad_token_id),
    ], dim=0)

    return input_ids, attention_mask, labels
