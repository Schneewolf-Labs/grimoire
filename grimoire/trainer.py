import fnmatch
import gc
import os
import math
import glob
import shutil
import logging

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import DistributedType, set_seed
from .config import TrainingConfig
from .data.common import LengthGroupedSampler
from .attention import enable_chunked_attention
from .quantized import enable_quantized_backward, fix_lora_dtypes


def _newton_schulz_5(G, steps=5):
    """Compute the matrix sign function via 5 Newton-Schulz iterations.

    Approximates G @ (G^T G)^{-1/2} which orthogonalizes the matrix.
    Uses quintic iteration coefficients from Bernstein & Bonev (2024).
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # bf16 on CUDA: NS is robust to low precision and bf16 matmuls are several
    # times faster than fp32. CPU (and GPUs without bf16) keep fp32 math.
    use_bf16 = G.is_cuda and torch.cuda.is_bf16_supported()
    X = G.bfloat16() if use_bf16 else G
    X = X / (X.norm() + 1e-7)
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.transpose(-1, -2)
    for _ in range(steps):
        if X.ndim == 2:
            A = X @ X.T
            B = torch.addmm(A, A, A, beta=b, alpha=c)
            X = torch.addmm(X, B, X, beta=a, alpha=1.0)
        else:
            A = X @ X.transpose(-1, -2)
            B = b * A + c * A @ A
            X = a * X + B @ X
    if tall:
        X = X.transpose(-1, -2)
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer — Momentum + Orthogonalization.

    Applies Newton-Schulz orthogonalization to the momentum buffer for 2D+
    parameters (linear layers). Non-matrix parameters (embeddings, biases,
    norms) should be handled by a separate AdamW optimizer passed via
    ``adam_optimizer``.

    Based on: https://github.com/KellerJordan/Muon

    Note: the inner AdamW is stepped from within Muon.step() and is not
    visible to accelerate or the LR scheduler — its learning rate stays
    fixed for the whole run.  Its state IS included in state_dict() so
    checkpoint resume preserves it.

    Args:
        params: Parameters for Muon (should be 2D+ tensors only).
        lr: Learning rate for Muon params (default: 0.02).
        momentum: Momentum coefficient (default: 0.95).
        nesterov: Use Nesterov momentum (default: True).
        ns_steps: Newton-Schulz iteration count (default: 5).
        adam_optimizer: AdamW optimizer for non-matrix params (optional).
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, adam_optimizer=None):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps)
        super().__init__(params, defaults)
        self.adam_optimizer = adam_optimizer

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None or p.numel() == 0 or p.grad.numel() == 0:
                    continue
                g = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(g)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)

                if nesterov:
                    g = g.add(buf, alpha=momentum)
                else:
                    g = buf

                # Orthogonalize via Newton-Schulz for 2D+ params
                orig_shape = g.shape
                if g.ndim > 2:
                    g = g.view(g.size(0), -1)
                g = _newton_schulz_5(g, steps=ns_steps)
                g = g.view(orig_shape)

                # Scale update by max(1, sqrt(fan_in / fan_out))
                # This normalizes the update magnitude across layers
                if g.ndim >= 2:
                    fan_in = g.shape[1] * (g[0].numel() // g.shape[1] if g.ndim > 2 else 1)
                    fan_out = g.shape[0]
                    scale = max(1, (fan_in / fan_out) ** 0.5)
                    p.add_(g, alpha=-lr * scale)
                else:
                    p.add_(g, alpha=-lr)

                state["step"] += 1

        # Step the inner AdamW for non-matrix params
        if self.adam_optimizer is not None:
            self.adam_optimizer.step()

        return loss

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if self.adam_optimizer is not None:
            self.adam_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        # Include the inner AdamW state — accelerate only sees this optimizer,
        # so without this the AdamW momentum would be lost on checkpoint resume
        state = super().state_dict()
        if self.adam_optimizer is not None:
            state["adam_optimizer"] = self.adam_optimizer.state_dict()
        return state

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        adam_state = state_dict.pop("adam_optimizer", None)
        super().load_state_dict(state_dict)
        if adam_state is not None and self.adam_optimizer is not None:
            self.adam_optimizer.load_state_dict(adam_state)

logger = logging.getLogger(__name__)


def _create_scheduler(name, optimizer, num_warmup_steps, num_training_steps):
    """Create a learning rate scheduler by name.

    Supported schedules: constant, constant_with_warmup, linear, cosine.
    Pure PyTorch implementation — no transformers dependency.
    """

    def _warmup_then(current_step, after_warmup_fn):
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)
        return after_warmup_fn(current_step)

    if name == "constant":

        def lr_lambda(_):
            return 1.0

    elif name == "constant_with_warmup":

        def lr_lambda(step):
            return _warmup_then(step, lambda _: 1.0)

    elif name == "linear":

        def lr_lambda(step):
            return _warmup_then(
                step,
                lambda s: max(
                    0.0,
                    (num_training_steps - s)
                    / max(1, num_training_steps - num_warmup_steps),
                ),
            )

    elif name == "cosine":

        def lr_lambda(step):
            return _warmup_then(
                step,
                lambda s: max(
                    0.0,
                    0.5
                    * (
                        1.0
                        + math.cos(
                            math.pi
                            * (s - num_warmup_steps)
                            / max(1, num_training_steps - num_warmup_steps)
                        )
                    ),
                ),
            )

    else:
        raise ValueError(
            f"Unknown scheduler: {name}. "
            "Choose from: linear, cosine, constant, constant_with_warmup"
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class Adafactor(torch.optim.Optimizer):
    """Memory-efficient optimizer with factored second moment estimates.

    Standalone implementation of Adafactor (Shazeer & Stern, 2018).
    For 2D+ parameters, stores row and column second-moment factors instead
    of the full matrix, reducing memory from O(mn) to O(m+n).
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=0.0,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    ):
        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            decay_rate=decay_rate,
            beta1=beta1,
            weight_decay=weight_decay,
            relative_step=relative_step,
            scale_parameter=scale_parameter,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _rms(tensor):
        if tensor.numel() == 0:
            return tensor.new_zeros((), dtype=torch.float32)
        return tensor.float().norm(2) / (tensor.numel() ** 0.5)

    @staticmethod
    def _decay_rate(step, decay_rate):
        return min(1.0 - step ** decay_rate, 1.0)

    @staticmethod
    def _rms_scale(param):
        # Tensor result (no host sync); applied via tensor math in step()
        return (param.float().norm(2) / (param.numel() ** 0.5)).clamp(min=1.0)

    @staticmethod
    def _relative_lr(warmup_init, step):
        if warmup_init:
            return min(1e-6 * step, 1.0 / math.sqrt(step))
        return min(1.0 / math.sqrt(step), 1.0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            eps1, eps2 = group["eps"]
            clip_threshold = group["clip_threshold"]
            decay_rate = group["decay_rate"]
            beta1 = group["beta1"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None or p.numel() == 0 or p.grad.numel() == 0:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients")

                state = self.state[p]
                factored = grad.dim() >= 2

                # Keep optimizer state in fp32 so small eps1 (1e-30) and squared
                # gradients never underflow to zero in bf16/fp16 (which would
                # produce 0 * inf = NaN on zero rows/cols or unrouted MoE experts).
                if len(state) == 0:
                    state["step"] = 0
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(
                            grad.shape[:-1], dtype=torch.float32, device=grad.device
                        )
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad.shape[:-2] + grad.shape[-1:],
                            dtype=torch.float32,
                            device=grad.device,
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros(
                            grad.shape, dtype=torch.float32, device=grad.device
                        )
                    if beta1 is not None:
                        state["exp_avg"] = torch.zeros(
                            grad.shape, dtype=torch.float32, device=grad.device
                        )

                state["step"] += 1

                # Compute learning rate
                lr = group["lr"]
                if group["relative_step"]:
                    lr = lr * self._relative_lr(
                        group["warmup_init"], state["step"]
                    )
                # Kept as a 0-d tensor (not folded into the float lr) so the
                # step never syncs GPU->CPU
                rms_scale = self._rms_scale(p) if group["scale_parameter"] else None

                # Second moment decay
                rho = min(self._decay_rate(state["step"], decay_rate), 1.0 - eps2)

                grad_fp32 = grad.float()
                # Add eps1 per Shazeer & Stern (2018) so zero rows/cols and
                # all-zero gradients (e.g. unrouted MoE experts) stay finite.
                grad_sq = grad_fp32.square().add_(eps1)
                if factored:
                    v_r = state["exp_avg_sq_row"]
                    v_c = state["exp_avg_sq_col"]
                    v_r.mul_(rho).add_(grad_sq.mean(dim=-1), alpha=1.0 - rho)
                    v_c.mul_(rho).add_(grad_sq.mean(dim=-2), alpha=1.0 - rho)
                    # Reconstruct rsqrt separately so r_factor * c_factor cannot
                    # underflow to 0 before rsqrt() (0 * inf = NaN).
                    r_factor = (
                        (v_r / v_r.mean(dim=-1, keepdim=True).clamp(min=eps1))
                        .clamp(min=eps1)
                        .rsqrt()
                        .unsqueeze(-1)
                    )
                    c_factor = v_c.clamp(min=eps1).rsqrt().unsqueeze(-2)
                    update = grad_fp32 * r_factor * c_factor
                else:
                    v = state["exp_avg_sq"]
                    v.mul_(rho).add_(grad_sq, alpha=1.0 - rho)
                    update = grad_fp32 * v.clamp(min=eps1).rsqrt()

                del grad_sq, grad_fp32
                # RMS clipping: divide by max(1, rms / threshold) on-device.
                # A zero update clamps to 1.0 (no-op) — no host sync needed.
                update.div_((self._rms(update) / clip_threshold).clamp_(min=1.0))

                # Optional momentum
                if beta1 is not None:
                    state["exp_avg"].mul_(beta1).add_(update, alpha=1.0 - beta1)
                    update = state["exp_avg"]

                if rms_scale is None:
                    # Weight decay (decoupled)
                    if weight_decay > 0:
                        p.add_(p, alpha=-weight_decay * lr)
                    p.add_(update.to(p.dtype), alpha=-lr)
                else:
                    # Tensor-valued lr: never pass it as alpha= (would sync).
                    # Out-of-place mul so exp_avg (momentum) isn't mutated.
                    if weight_decay > 0:
                        p.sub_((p.float() * (weight_decay * lr * rms_scale)).to(p.dtype))
                    p.sub_((update * (lr * rms_scale)).to(p.dtype))

        return loss


class GrimoireTrainer:
    """Multi-GPU training loop powered by accelerate.

    Works with any loss function that implements:
        loss, metrics = loss_fn(model, batch, training=True)
        collator = loss_fn.create_collator(pad_token_id)
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: TrainingConfig,
        loss_fn,
        train_dataset,
        eval_dataset=None,
        data_collator=None,
        peft_config=None,
        callbacks=None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.loss_fn = loss_fn
        self.callbacks = callbacks or []
        self.global_step = 0
        self.current_epoch = 0
        self._stop_requested = False

        # Ensure pad token exists
        if tokenizer.pad_token is None:
            logger.warning("Tokenizer has no pad_token, using eos_token as pad_token")
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Resize embeddings if tokenizer has more tokens than the model
        # (common with abliterated/extended models).  Without this, any
        # token ID >= vocab_size causes an out-of-bounds nn.Embedding
        # lookup on GPU — an async CUDA error that surfaces later at the
        # next synchronize() call (typically eval), making it look like
        # eval is broken.  TRL does this automatically; we must too.
        if hasattr(model, "get_input_embeddings") and hasattr(model, "resize_token_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None:
                embedding_size = getattr(emb, "num_embeddings", None)
                if embedding_size is None:
                    embedding_size = emb.weight.shape[0]
                if len(tokenizer) > embedding_size:
                    logger.warning(
                        f"Tokenizer vocab ({len(tokenizer)}) > model embeddings ({embedding_size}). "
                        f"Resizing embeddings to match tokenizer."
                    )
                    model.resize_token_embeddings(len(tokenizer))

        # Apply Liger Kernel patches (RMSNorm, RoPE, SwiGLU, GeGLU).  Must run
        # before PEFT / kbit prep because those wrap or replace the modules
        # Liger targets.  We disable the cross-entropy kernels since grimoire
        # computes loss externally from logits — those kernels only activate
        # when `labels` is passed to model.forward().  Stacks cleanly with
        # bitsandbytes: bnb quantizes linears, Liger patches norms/activations.
        if config.use_liger:
            self._apply_liger_kernel(model)

        # Eager-only attention (DeepSeek-V4) materializes full-sequence logits per layer;
        # compute it in checkpointed query blocks instead. See grimoire/attention.py.
        enable_chunked_attention(model)

        # Apply PEFT / LoRA
        if peft_config is not None:
            from peft import get_peft_model

            if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
                model = self._prepare_kbit_model(model, config)
            # Native FP8/FP4 checkpoints (e.g. DeepSeek-V4): backprop through the frozen
            # quantized kernels instead of dequantizing the model. See grimoire/quantized.py.
            quantized = enable_quantized_backward(model)
            model = get_peft_model(model, peft_config)
            if quantized:
                fix_lora_dtypes(model)
            if hasattr(model, "print_trainable_parameters"):
                model.print_trainable_parameters()

        # Freeze selected modules (e.g. vision towers, embeddings, or heads in full FT)
        freeze_stats = None
        if config.freeze_modules:
            freeze_stats = self._apply_freeze_modules(model, config.freeze_modules)

        # Disable dropout for training stability (important for preference learning)
        if config.disable_dropout:
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0

        # Disable KV cache at the config level — transformers.Trainer always
        # does this (TrainingArguments.use_cache defaults to False).  Even
        # though we pass use_cache=False as a forward kwarg, some model
        # architectures (e.g. Qwen) have internal layers that check
        # model.config.use_cache directly.  Without this, the model may
        # allocate or manage KV cache tensors during training, wasting
        # memory and potentially causing CUDA errors.
        if hasattr(model, "config"):
            model.config.use_cache = False

        # Gradient checkpointing (use_reentrant=False for DDP/FSDP compatibility)
        if config.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        # Record per-parameter floating-point dtypes before torch.compile / FSDP
        # prepare (which may upcast trainable params to fp32 for mixed precision),
        # so FSDP save_model() preserves original bf16/fp16 checkpoint dtypes.
        self._initial_param_dtypes = {
            name: p.dtype
            for name, p in model.named_parameters(remove_duplicate=False)
            if p.is_floating_point()
        }

        # torch.compile for fused CUDA kernels (PyTorch 2.0+)
        if config.torch_compile:
            # dynamic=True: batch sequence lengths vary step to step; avoid
            # recompiling for every new shape
            model = torch.compile(model, dynamic=True)

        # Initialize accelerator
        tracker_kwargs = {}
        if config.log_with == "wandb":
            wandb_kwargs = {}
            if config.run_name:
                wandb_kwargs["name"] = config.run_name
            if config.wandb_tags:
                wandb_kwargs["tags"] = config.wandb_tags
            if config.wandb_notes:
                wandb_kwargs["notes"] = config.wandb_notes
            tracker_kwargs["wandb"] = wandb_kwargs

        self.accelerator = Accelerator(
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=config.log_with,
            project_dir=config.output_dir,
        )

        set_seed(config.seed)

        # Data collator — use loss function's default if not provided
        if data_collator is None:
            data_collator = loss_fn.create_collator(tokenizer.pad_token_id)

        # Dataloaders
        train_sampler = None
        if config.group_by_length:
            train_sampler = LengthGroupedSampler(train_dataset, batch_size=config.batch_size)
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            collate_fn=data_collator,
            num_workers=config.dataloader_num_workers,
            pin_memory=config.dataloader_pin_memory,
            drop_last=True,
        )

        self.eval_dataloader = None
        if eval_dataset is not None:
            eval_bs = config.eval_batch_size or config.batch_size
            self.eval_dataloader = DataLoader(
                eval_dataset,
                batch_size=eval_bs,
                shuffle=False,
                collate_fn=data_collator,
                num_workers=config.dataloader_num_workers,
                pin_memory=config.dataloader_pin_memory,
                drop_last=False,
            )

        if freeze_stats is not None:
            frozen_params, trainable_params, total_params = freeze_stats
            pct = (100.0 * trainable_params / total_params) if total_params else 0.0
            self._log_info(
                f"Frozen {frozen_params:,} parameters via freeze_modules={config.freeze_modules}; "
                f"trainable: {trainable_params:,} / {total_params:,} ({pct:.2f}%)"
            )

        # LR scheduler step count is computed from the UNSHARDED dataloader
        # (num_processes x the per-process update count).  That is the unit
        # AcceleratedScheduler expects: it steps the scheduler num_processes
        # times per optimizer step, so the schedule still completes exactly at
        # the end of training.
        scheduler_total_steps = (
            math.ceil(len(self.train_dataloader) / config.gradient_accumulation_steps)
            * config.num_epochs
        )

        warmup_steps = (
            config.warmup_steps
            if config.warmup_steps > 0
            else int(scheduler_total_steps * config.warmup_ratio)
        )

        # Under FSDP, accelerate requires preparing the model *before* creating
        # the optimizer so parameter views/FlatParameters match the sharded model.
        if self.accelerator.distributed_type == DistributedType.FSDP:
            self.model = self.accelerator.prepare(model)
            optimizer = self._create_optimizer(self.model)
            lr_scheduler = _create_scheduler(
                config.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=scheduler_total_steps,
            )
            self.optimizer, self.train_dataloader, self.lr_scheduler = (
                self.accelerator.prepare(optimizer, self.train_dataloader, lr_scheduler)
            )
        else:
            optimizer = self._create_optimizer(model)
            lr_scheduler = _create_scheduler(
                config.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=scheduler_total_steps,
            )
            # Prepare with accelerator (handles DDP, DeepSpeed wrapping)
            self.model, self.optimizer, self.train_dataloader, self.lr_scheduler = (
                self.accelerator.prepare(model, optimizer, self.train_dataloader, lr_scheduler)
            )

        if self.eval_dataloader is not None:
            self.eval_dataloader = self.accelerator.prepare(self.eval_dataloader)

        # Actual optimization steps this process will take — computed from the
        # PREPARED (sharded) dataloader.  Under multi-GPU this is
        # scheduler_total_steps / num_processes; using the pre-prepare count
        # here would inflate the progress bar and train/progress by
        # num_processes x.
        num_update_steps_per_epoch = math.ceil(
            len(self.train_dataloader) / config.gradient_accumulation_steps
        )
        self.max_steps = num_update_steps_per_epoch * config.num_epochs

        # Init experiment tracking
        if config.log_with:
            self.accelerator.init_trackers(
                config.project_name or "grimoire",
                config=_config_to_dict(config),
                init_kwargs=tracker_kwargs,
            )

        # NEFTune: add uniform noise to embeddings during training
        self._neftune_hook_handle = None
        if config.neftune_alpha is not None and config.neftune_alpha > 0:
            self._neftune_hook_handle = self._register_neftune_hook(config.neftune_alpha)

        # PEFT runs checkpoint the adapter, not the frozen base model
        self._register_peft_checkpoint_hooks()

        # Resume from checkpoint
        if config.resume_from_checkpoint:
            self.accelerator.load_state(config.resume_from_checkpoint)
            # Extract step number from checkpoint directory name
            try:
                self.global_step = int(config.resume_from_checkpoint.rstrip("/").split("-")[-1])
            except ValueError:
                logger.warning("Could not parse step from checkpoint path, starting from step 0")

    def train(self):
        config = self.config

        # Pre-flight: validate that token IDs are within embedding bounds.
        # Out-of-bounds IDs cause async CUDA errors that surface later at
        # unrelated operations (flash-attn, cuBLAS, etc.), making them
        # extremely hard to diagnose.
        self._validate_token_ids()
        self._check_rollout_compat()

        self._log_info("***** Starting training *****")
        self._log_info(f"  Num examples = {len(self.train_dataloader.dataset)}")
        self._log_info(f"  Num epochs = {config.num_epochs}")
        self._log_info(f"  Batch size per device = {config.batch_size}")
        self._log_info(
            f"  Total batch size = "
            f"{config.batch_size * self.accelerator.num_processes * config.gradient_accumulation_steps}"
        )
        self._log_info(f"  Gradient accumulation steps = {config.gradient_accumulation_steps}")
        self._log_info(f"  Total optimization steps = {self.max_steps}")
        self._log_info(f"  Number of processes = {self.accelerator.num_processes}")

        self._fire("on_train_begin")

        if config.eval_on_start and self.eval_dataloader:
            self.evaluate()

        # Handle resuming mid-epoch
        num_update_steps_per_epoch = math.ceil(
            len(self.train_dataloader) / config.gradient_accumulation_steps
        )
        starting_epoch = self.global_step // num_update_steps_per_epoch if self.global_step > 0 else 0
        resume_step_in_epoch = self.global_step - (starting_epoch * num_update_steps_per_epoch)

        # Progress bar (main process only)
        progress_bar = tqdm(
            total=self.max_steps,
            initial=self.global_step,
            desc="Training",
            disable=not self.accelerator.is_main_process,
            dynamic_ncols=True,
        )

        for epoch in range(starting_epoch, config.num_epochs):
            self.current_epoch = epoch
            self._fire("on_epoch_begin", epoch=epoch)
            self.model.train()

            # Skip already-completed batches when resuming
            active_dataloader = self.train_dataloader
            if epoch == starting_epoch and resume_step_in_epoch > 0:
                active_dataloader = self.accelerator.skip_first_batches(
                    self.train_dataloader,
                    resume_step_in_epoch * config.gradient_accumulation_steps,
                )

            running_loss = 0.0
            steps_in_epoch = 0

            for step, batch in enumerate(active_dataloader):
                with self.accelerator.accumulate(self.model):
                    # Online methods (e.g. GRPO) turn a prompt-only batch into a
                    # scored experience batch (generate + reward + advantages)
                    # before the loss. Offline losses don't define rollout() and
                    # the batch passes straight through unchanged.
                    if hasattr(self.loss_fn, "rollout"):
                        batch = self.loss_fn.rollout(self.model, batch)
                    loss, metrics = self.loss_fn(self.model, batch, training=True)
                    del batch  # Free input tensors before backward
                    self.accelerator.backward(loss)

                    if config.max_grad_norm and self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), config.max_grad_norm)

                    self.optimizer.step()
                    # Only step LR when the optimizer actually updated —
                    # fp16 GradScaler may skip steps on inf/nan gradients
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.lr_scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                # Only count actual optimization steps (after gradient accumulation)
                if self.accelerator.sync_gradients:
                    self.global_step += 1
                    steps_in_epoch += 1
                    step_loss = loss.detach().item()
                    running_loss += step_loss

                    # Update progress bar
                    avg_loss = running_loss / steps_in_epoch
                    lr = self.lr_scheduler.get_last_lr()[0]
                    progress_bar.update(1)
                    progress_bar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

                    self._fire("on_step_end", step=self.global_step, loss=step_loss, metrics=metrics)

                    # Logging
                    if self.global_step % config.logging_steps == 0:
                        progress = self.global_step / self.max_steps
                        log_metrics = {
                            "train/loss": avg_loss,
                            "train/learning_rate": lr,
                            "train/epoch": epoch + (step + 1) / len(self.train_dataloader),
                            "train/global_step": self.global_step,
                            "train/progress": progress,
                            **{f"train/{k}": v for k, v in metrics.items()},
                        }
                        self._log_metrics(log_metrics)
                        self._fire("on_log", metrics=log_metrics)

                    # Evaluation
                    if config.eval_steps and self.eval_dataloader and self.global_step % config.eval_steps == 0:
                        try:
                            self.evaluate()
                        except RuntimeError as e:
                            self._log_info(f"Eval failed at step {self.global_step}: {e}")
                            if _is_cuda_error(e):
                                self._log_info("CUDA context corrupted — stopping training")
                                self._stop_requested = True
                        self.model.train()

                    # Checkpointing
                    if config.save_steps and self.global_step % config.save_steps == 0:
                        try:
                            self._save_checkpoint()
                        except RuntimeError as e:
                            self._log_info(f"Checkpoint failed at step {self.global_step}: {e}")

                    # Graceful stop
                    if self._stop_requested:
                        self._log_info(f"Stopping early at step {self.global_step}")
                        break

            self._fire("on_epoch_end", epoch=epoch)

            if self._stop_requested:
                break

            if config.save_on_epoch_end:
                try:
                    self._save_checkpoint()
                except RuntimeError as e:
                    self._log_info(f"End-of-epoch checkpoint failed: {e}")

            if self.eval_dataloader:
                try:
                    self.evaluate()
                except RuntimeError as e:
                    self._log_info(f"End-of-epoch eval failed: {e}")
                    if _is_cuda_error(e):
                        self._log_info("CUDA context corrupted — stopping training")
                        self._stop_requested = True

        progress_bar.close()
        self._fire("on_train_end")

        # Remove NEFTune hook so the model produces clean outputs for inference
        if self._neftune_hook_handle is not None:
            self._neftune_hook_handle.remove()
            self._neftune_hook_handle = None

        if config.log_with:
            self.accelerator.end_training()

        self._log_info("***** Training complete *****")

    @torch.no_grad()
    def evaluate(self):
        """Run evaluation loop and return metrics."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Disable gradient checkpointing during eval — it interacts badly
        # with torch.no_grad() on quantized models (bitsandbytes 4-bit),
        # causing CUDA illegal memory access.  TRL does the same thing via
        # its disable_gradient_checkpointing context manager.
        # Unwrap first: under DDP the outer wrapper doesn't expose
        # is_gradient_checkpointing, so checkpointing would stay on.
        unwrapped = self.accelerator.unwrap_model(self.model)
        grad_ckpt_was_enabled = getattr(unwrapped, "is_gradient_checkpointing", False)
        if grad_ckpt_was_enabled:
            unwrapped.gradient_checkpointing_disable()

        self.model.eval()
        total_loss = 0.0
        total_metrics = {}
        total_samples = 0
        num_batches = 0
        eval_total = len(self.eval_dataloader)
        log_every = max(1, eval_total // 10)

        eval_iter = tqdm(
            self.eval_dataloader,
            total=eval_total,
            desc="Evaluating",
            disable=not self.accelerator.is_main_process,
            leave=False,
            dynamic_ncols=True,
        )
        for batch in eval_iter:
            # Determine sample count before handing batch to loss_fn (which may delete keys)
            batch_samples = next(iter(batch.values())).shape[0]

            loss, metrics = self.loss_fn(self.model, batch, training=False)

            # Reduce loss across all processes (average, not gather+mean)
            loss = self.accelerator.reduce(loss, reduction="mean")
            # Weight by sample count so eval/loss is invariant to eval_batch_size
            total_loss += loss.item() * batch_samples
            total_samples += batch_samples

            # Reduce metrics across all processes (batched into single tensor)
            if metrics:
                keys = sorted(metrics.keys())
                vals = torch.tensor([metrics[k] for k in keys], device=self.accelerator.device)
                vals = self.accelerator.reduce(vals, reduction="mean")
                for k, v in zip(keys, vals.tolist()):
                    total_metrics[k] = total_metrics.get(k, 0.0) + v * batch_samples
            num_batches += 1
            eval_iter.set_postfix(loss=f"{total_loss / max(total_samples, 1):.4f}")

            if num_batches % log_every == 0:
                self._log_info(f"  Eval progress: {num_batches}/{eval_total} — loss: {total_loss / max(total_samples, 1):.4f}")

            del batch, loss, metrics

        avg_loss = total_loss / max(total_samples, 1)
        avg_metrics = {k: v / max(total_samples, 1) for k, v in total_metrics.items()}

        eval_results = {"eval/loss": avg_loss, **{f"eval/{k}": v for k, v in avg_metrics.items()}}

        self._log_info(f"  Eval — loss: {avg_loss:.4f}" + "".join(f" | {k}: {v:.4f}" for k, v in avg_metrics.items()))
        self._log_metrics(eval_results)
        self._fire("on_evaluate", metrics=eval_results)

        # Restore gradient checkpointing and training mode
        if grad_ckpt_was_enabled:
            unwrapped.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.model.train()

        # Defragment CUDA memory before returning to training.
        # Eval forward passes create allocations of varying sizes that
        # fragment the memory pool.  Without this, the next training
        # backward pass may fail to find a contiguous block (OOM despite
        # having enough total free memory).
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

        return eval_results

    def request_stop(self):
        """Request graceful stop at the end of the current step."""
        self._stop_requested = True
        self._log_info("Stop requested — will stop after current step")

    @property
    def stopped_early(self):
        """Whether training was stopped early via request_stop()."""
        return self._stop_requested

    def save_model(self, output_dir=None):
        """Save the final model and tokenizer.

        Note: must be called on *all* processes in distributed runs (DDP/FSDP),
        because barriers and FSDP state-dict gathering are collective operations.
        """
        output_dir = output_dir or self.config.output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.accelerator.wait_for_everyone()
        unwrapped = self.accelerator.unwrap_model(self.model)
        if self.accelerator.distributed_type == DistributedType.FSDP:
            # Collective across all ranks: gathers full state dict onto rank 0
            # (according to the FSDP plugin's state_dict_type / offload settings).
            state_dict = self.accelerator.get_state_dict(self.model)
            if self.accelerator.is_main_process:
                # Accelerate's FSDP prepare upcasts trainable bf16/fp16 params to fp32
                # when mixed_precision is active. Restore each parameter's original
                # floating-point dtype in-place to avoid doubling checkpoint size on
                # disk (and peak CPU RAM during save).
                initial_dtypes = getattr(self, "_initial_param_dtypes", None)
                if isinstance(state_dict, dict) and initial_dtypes:
                    for k in list(state_dict.keys()):
                        v = state_dict[k]
                        if isinstance(v, torch.Tensor) and v.dtype == torch.float32:
                            target_dtype = initial_dtypes.get(k)
                            if target_dtype in (torch.bfloat16, torch.float16):
                                state_dict[k] = v.to(dtype=target_dtype)
                unwrapped.save_pretrained(
                    output_dir,
                    is_main_process=True,
                    save_function=self.accelerator.save,
                    state_dict=state_dict,
                )
            del state_dict
        else:
            unwrapped.save_pretrained(
                output_dir,
                is_main_process=self.accelerator.is_main_process,
                save_function=self.accelerator.save,
            )
        if self.accelerator.is_main_process:
            self.tokenizer.save_pretrained(output_dir)
            self._fix_nested_state_dict_keys(output_dir)
            self._log_info(f"Model saved to {output_dir}")
        self.accelerator.wait_for_everyone()

    @staticmethod
    def _fix_nested_state_dict_keys(output_dir):
        """Fix repeated .language_model nesting in saved VLM safetensors.

        Some PEFT + VLM combinations produce keys like
        model.language_model.language_model.language_model.layers.0...
        This collapses repeated nesting and fixes visual keys saved under
        the wrong prefix.
        """
        import re
        _nested_re = re.compile(r"(\.language_model){2,}")
        index_path = os.path.join(output_dir, "model.safetensors.index.json")
        single_path = os.path.join(output_dir, "model.safetensors")

        def _needs_fix(keys):
            return any(_nested_re.search(k) or ".language_model.visual." in k for k in keys)

        def _fix(key):
            key = _nested_re.sub(".language_model", key)
            if ".language_model.visual." in key:
                key = key.replace(".language_model.visual.", ".visual.", 1)
            return key

        try:
            from safetensors.torch import load_file, save_file
            from collections import OrderedDict
            import json as _json

            if os.path.exists(index_path):
                with open(index_path) as f:
                    index = _json.load(f)
                if not _needs_fix(index["weight_map"]):
                    return
                new_map = {}
                for shard_name in set(index["weight_map"].values()):
                    shard_path = os.path.join(output_dir, shard_name)
                    tensors = load_file(shard_path)
                    fixed = OrderedDict((_fix(k), v) for k, v in tensors.items())
                    save_file(fixed, shard_path)
                    for new_key in fixed:
                        new_map[new_key] = shard_name
                index["weight_map"] = new_map
                with open(index_path, "w") as f:
                    _json.dump(index, f, indent=2, sort_keys=True)

            elif os.path.exists(single_path):
                tensors = load_file(single_path)
                if not _needs_fix(tensors):
                    return
                fixed = OrderedDict((_fix(k), v) for k, v in tensors.items())
                save_file(fixed, single_path)

        except ImportError:
            pass  # safetensors not available — skip

    # ---- Internal helpers ----

    @staticmethod
    def _apply_liger_kernel(model):
        """Patch the model with Liger Kernel fused Triton ops.

        Liger auto-detects the model architecture from ``model.config.model_type``
        and patches supported layers in place (RMSNorm, RoPE, SwiGLU/GeGLU, etc).
        CE kernels are disabled because grimoire computes loss from logits
        externally — fused_linear_cross_entropy only activates when ``labels``
        is passed to ``model.forward()``.
        """
        try:
            from liger_kernel.transformers import _apply_liger_kernel_to_instance
        except ImportError as e:
            raise ImportError(
                "use_liger=True requires liger-kernel. "
                "Install with: pip install 'grimoire-rl[liger]'"
            ) from e
        _apply_liger_kernel_to_instance(
            model=model,
            cross_entropy=False,
            fused_linear_cross_entropy=False,
        )

    @staticmethod
    def _prepare_kbit_model(model, config):
        """Prepare a bitsandbytes-quantized model for LoRA training.

        peft's ``prepare_model_for_kbit_training`` upcasts EVERY non-quantized
        fp16/bf16 parameter to fp32 — including ``embed_tokens`` and ``lm_head``,
        which bitsandbytes never quantizes.  On 128k+-vocab models that is
        roughly 1B params doubled to fp32 (~4 GB of extra VRAM), which makes
        4-bit QLoRA look like the full weights are still resident.

        ``config.kbit_upcast`` controls the behavior:
          - "norms" (default): upcast only 1-D params (RMSNorm/LayerNorm
            weights, biases) — the ones that matter for numerical stability
            and cost ~nothing.  Embeddings and lm_head keep their loaded
            half precision.
          - "all": delegate to peft's prepare_model_for_kbit_training
            (the old behavior).
          - "none": no upcast at all.

        Gradient checkpointing is NOT enabled here — the trainer enables it
        on the PEFT-wrapped model right after this (use_reentrant=False, plus
        enable_input_require_grads), matching what peft's prep would do.
        """
        upcast = config.kbit_upcast
        if upcast not in ("norms", "all", "none"):
            raise ValueError(
                f"Unknown kbit_upcast: {upcast!r}. Choose from: norms, all, none"
            )

        if upcast == "all":
            from peft import prepare_model_for_kbit_training

            # use_reentrant=False is required for flash attention backward.
            # The interaction between gradient checkpointing +
            # torch.no_grad() + quantized weights is handled by
            # _disable_grad_checkpointing() in the loss functions.
            return prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=config.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

        for param in model.parameters():
            param.requires_grad = False

        if upcast == "norms":
            upcast_numel = 0
            kept_numel = 0
            for param in model.parameters():
                if param.dtype not in (torch.float16, torch.bfloat16):
                    continue
                if param.ndim <= 1:
                    param.data = param.data.to(torch.float32)
                    upcast_numel += param.numel()
                else:
                    kept_numel += param.numel()
            logger.info(
                "kbit prep: upcast %.2fM norm/bias params to fp32; kept %.2fM "
                "params (embeddings/lm_head) in half precision. Set "
                "kbit_upcast='all' for peft's full fp32 upcast.",
                upcast_numel / 1e6, kept_numel / 1e6,
            )
        return model

    def _register_neftune_hook(self, alpha):
        """Register a forward hook that adds uniform noise to embeddings during training.

        NEFTune (Jain et al., 2023) adds noise scaled by alpha / sqrt(seq_len * hidden_dim)
        to the embedding output. The hook is only active when the model is in training mode.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        embeddings = unwrapped.get_input_embeddings()

        def neftune_forward_hook(module, input, output):
            if module.training:
                dims = output.size(1) * output.size(2)
                mag_norm = alpha / dims ** 0.5
                return output + torch.zeros_like(output).uniform_(-mag_norm, mag_norm)
            return output

        return embeddings.register_forward_hook(neftune_forward_hook)

    def _check_rollout_compat(self):
        """Guard incompatible distributed setups for online (rollout) methods.

        A method that exposes rollout() calls model.generate(), which needs full
        model weights — impossible under DeepSpeed ZeRO-3, where parameters are
        partitioned across ranks. Fail loudly here rather than deadlocking or
        producing garbage generations mid-run. Offline losses are unaffected.
        """
        if not hasattr(self.loss_fn, "rollout"):
            return
        plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        if plugin is not None and getattr(plugin, "zero_stage", None) == 3:
            raise RuntimeError(
                f"{type(self.loss_fn).__name__} runs an online rollout phase "
                "(model.generate()), which needs full weight access and is "
                "incompatible with DeepSpeed ZeRO-3. Use ZeRO-2 or lower, or FSDP."
            )

    def _validate_token_ids(self):
        """Check that dataset token IDs fit within the model's embedding table.

        An out-of-bounds embedding lookup silently corrupts CUDA memory and
        surfaces later as an unrelated illegal-memory-access error in flash
        attention, cuBLAS, or other kernels — extremely hard to diagnose.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        if not hasattr(unwrapped, "get_input_embeddings"):
            return
        emb = unwrapped.get_input_embeddings()
        if emb is None:
            return
        # Under FSDP, emb.weight may be a sharded 1D flat parameter outside
        # forward; num_embeddings always reflects the true vocab size.
        vocab_size = getattr(emb, "num_embeddings", None)
        if vocab_size is None:
            vocab_size = emb.weight.shape[0]

        # Scan a few raw examples from the dataset (CPU-only, no GPU cost,
        # doesn't consume dataloader batches).
        dataset = self.train_dataloader.dataset
        n_to_check = min(len(dataset), 50)
        for i in range(n_to_check):
            example = dataset[i]
            for key in ("input_ids", "chosen_input_ids", "rejected_input_ids"):
                ids = example.get(key)
                if ids is None:
                    continue
                max_id = max(ids) if isinstance(ids, list) else ids.max().item()
                if max_id >= vocab_size:
                    raise ValueError(
                        f"Token ID {max_id} in '{key}' (example {i}) exceeds "
                        f"model embedding table size ({vocab_size}). The dataset "
                        f"was likely tokenized with a different tokenizer or "
                        f"the model's vocabulary is smaller than expected."
                    )

    @staticmethod
    def _apply_freeze_modules(model, patterns):
        """Freeze parameters matching any pattern in ``patterns``.

        Patterns containing glob metacharacters (``*``, ``?``, ``[``) are
        matched via :func:`fnmatch.fnmatchcase`; otherwise a substring check
        against each parameter name is used.
        """
        frozen = 0
        trainable = 0
        total = 0
        for name, param in model.named_parameters():
            numel = param.numel()
            total += numel
            matched = any(
                fnmatch.fnmatchcase(name, pat)
                if any(ch in pat for ch in "*?[")
                else (pat in name)
                for pat in patterns
            )
            if matched:
                param.requires_grad_(False)
            if param.requires_grad:
                trainable += numel
            else:
                frozen += numel
        return frozen, trainable, total

    def _create_optimizer(self, model):
        no_decay = ["bias", "layer_norm.weight", "LayerNorm.weight"]
        param_groups = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        param_groups = [g for g in param_groups if g["params"]]
        if not param_groups:
            raise ValueError(
                "No trainable parameters found — check freeze_modules or PEFT configuration."
            )

        lr = self.config.learning_rate

        opt = self.config.optimizer

        if opt in ("adamw", "adamw_torch", "adamw_hf"):
            kwargs = {}
            if torch.cuda.is_available() and all(
                p.is_cuda for g in param_groups for p in g["params"]
            ):
                kwargs["fused"] = True
            return torch.optim.AdamW(param_groups, lr=lr, **kwargs)
        elif opt in ("adamw_8bit", "adamw_bnb_8bit"):
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(param_groups, lr=lr)
        elif opt == "paged_adamw_8bit":
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW8bit(param_groups, lr=lr)
        elif opt in ("paged_adamw_32bit", "paged_adamw"):
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW32bit(param_groups, lr=lr)
        elif opt == "adafactor":
            return Adafactor(
                param_groups,
                lr=lr,
                relative_step=self.config.adafactor_relative_step,
                scale_parameter=self.config.adafactor_scale_parameter,
                warmup_init=self.config.adafactor_warmup_init,
                decay_rate=self.config.adafactor_decay_rate,
                beta1=self.config.adafactor_beta1,
                clip_threshold=self.config.adafactor_clip_threshold,
            )
        elif opt == "muon":
            return self._create_muon_optimizer(model, lr)
        elif opt == "sgd":
            return torch.optim.SGD(param_groups, lr=lr, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {opt}")

    def _create_muon_optimizer(self, model, lr):
        """Create a Muon optimizer with AdamW for non-matrix params.

        Muon applies Newton-Schulz orthogonalization to momentum updates for
        2D+ parameters (linear layers), while using AdamW for 1D parameters
        (embeddings, biases, layer norms). The embedding/head params use a
        lower learning rate (0.1x) since they benefit from more conservative
        updates.
        """
        muon_params = []
        adam_decay_params = []
        adam_no_decay_params = []

        no_decay = ["bias", "layer_norm.weight", "LayerNorm.weight"]

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Muon works on 2D+ params (linear layers) that aren't embeddings
            if param.ndim >= 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(param)
            elif any(nd in name for nd in no_decay):
                adam_no_decay_params.append(param)
            else:
                adam_decay_params.append(param)

        adam_lr = lr * 0.1
        adam_groups = [
            g
            for g in (
                {"params": adam_decay_params, "weight_decay": self.config.weight_decay},
                {"params": adam_no_decay_params, "weight_decay": 0.0},
            )
            if g["params"]
        ]
        adam_optimizer = None
        if adam_groups:
            kwargs = {}
            if torch.cuda.is_available() and all(
                p.is_cuda for g in adam_groups for p in g["params"]
            ):
                kwargs["fused"] = True
            adam_optimizer = torch.optim.AdamW(
                adam_groups,
                lr=adam_lr,
                **kwargs,
            )

        return Muon(muon_params, lr=lr, momentum=0.95, adam_optimizer=adam_optimizer)

    def _register_peft_checkpoint_hooks(self):
        """Make ``accelerator.save_state`` write the adapter instead of the whole model.

        For a LoRA run the base weights are frozen, so a full checkpoint stores tens of
        gigabytes of tensors that are identical to the ones already on disk — once per epoch.
        A 12B PEFT run writes ~25 GB per checkpoint to preserve a ~456 MB adapter.

        The hooks also make checkpoints directly loadable with
        ``PeftModel.from_pretrained(base, "checkpoint-N")``. Pulling adapter tensors out of a
        full checkpoint by hand is a trap: the live module stores the *active adapter name* in
        its keys (``lora_A.default.weight``), while ``load_adapter`` inserts the name it is
        given. Mismatched keys are skipped silently, so a hand-extracted adapter loads at its
        initial value and evaluates exactly like the base model with no error raised.
        ``save_pretrained`` writes the normalised names, so this avoids the whole class of
        problem.
        """
        model = self.accelerator.unwrap_model(self.model)
        if not (hasattr(model, "save_pretrained") and hasattr(model, "peft_config")):
            return

        def save_hook(models, weights, output_dir):
            for m in models:
                unwrapped = self.accelerator.unwrap_model(m)
                if self.accelerator.is_main_process:
                    unwrapped.save_pretrained(output_dir)
            # Drop the full state dicts so accelerate does not write them. This must happen on
            # every process, not just the main one, or the ranks disagree about what was saved.
            weights.clear()

        def load_hook(models, input_dir):
            from peft import load_peft_weights, set_peft_model_state_dict

            while models:
                m = models.pop()
                unwrapped = self.accelerator.unwrap_model(m)
                state = load_peft_weights(input_dir)
                incompatible = set_peft_model_state_dict(unwrapped, state)
                unexpected = getattr(incompatible, "unexpected_keys", None)
                if unexpected:
                    logger.warning(f"Adapter checkpoint had {len(unexpected)} unexpected keys")

        self.accelerator.register_save_state_pre_hook(save_hook)
        self.accelerator.register_load_state_pre_hook(load_hook)
        self._peft_checkpointing = True
        logger.info("PEFT detected — checkpoints will contain the adapter only")

    def _save_checkpoint(self):
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint-{self.global_step}")
        self.accelerator.save_state(checkpoint_dir)
        self._fire("on_save", path=checkpoint_dir)
        self._log_info(f"Checkpoint saved to {checkpoint_dir}")

        if self.accelerator.is_main_process and self.config.save_total_limit:
            self._rotate_checkpoints()

    def _rotate_checkpoints(self):
        checkpoints = sorted(
            glob.glob(os.path.join(self.config.output_dir, "checkpoint-*")),
            key=lambda x: int(x.rsplit("-", 1)[-1]),
        )
        if len(checkpoints) > self.config.save_total_limit:
            for old in checkpoints[: len(checkpoints) - self.config.save_total_limit]:
                shutil.rmtree(old)
                logger.debug(f"Deleted old checkpoint: {old}")

    def _log_metrics(self, metrics):
        if self.config.log_with:
            self.accelerator.log(metrics, step=self.global_step)
        if self.accelerator.is_main_process:
            parts = [f"{k}: {_fmt(v)}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items()]
            logger.info(f"[step {self.global_step}] {' | '.join(parts)}")

    def _log_info(self, msg):
        if self.accelerator.is_main_process:
            logger.info(msg)

    def _fire(self, event, **kwargs):
        for cb in self.callbacks:
            fn = getattr(cb, event, None)
            if fn:
                fn(self, **kwargs)


def _fmt(v):
    """Format a float for logging — use scientific notation for very small values."""
    if abs(v) < 1e-3 and v != 0.0:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _is_cuda_error(exc):
    """Check if a RuntimeError is a fatal CUDA error (corrupted context, unrecoverable)."""
    msg = str(exc).lower()
    return "cuda error" in msg or "cuda" in msg and "illegal" in msg


def _config_to_dict(config):
    """Convert a dataclass config to a dict for experiment tracking."""
    return {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
