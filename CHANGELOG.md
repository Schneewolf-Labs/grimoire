# Changelog

All notable changes to Grimoire will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.3.0] - 2026-12-25

### Added
- **PyTorch FSDP lifecycle support.** `GrimoireTrainer` now prepares the model via `accelerator.prepare(model)` before constructing the optimizer under `DistributedType.FSDP` so optimizer state binds to sharded parameters, performs collective state-dict gathering in `save_model()` across all ranks while restoring initial `bfloat16`/`float16` parameter dtypes on rank 0 (preventing 2× `float32` checkpoint bloat under mixed precision), and uses `embedding.num_embeddings` in `_validate_token_ids()` for 1-D flat sharded embeddings (#59).
- **Selective module freezing (`TrainingConfig.freeze_modules`).** Accepts a list of parameter/module name patterns to freeze prior to DDP/FSDP wrapping (e.g., embeddings, `lm_head`, or vision towers during full fine-tuning) and logs frozen vs. trainable parameter counts (#59).
- **Adafactor config wiring.** Exposes `adafactor_decay_rate`, `adafactor_beta1`, `adafactor_clip_threshold`, `adafactor_relative_step`, `adafactor_scale_parameter`, and `adafactor_warmup_init` on `TrainingConfig` and forwards them into `Adafactor` (#59).

### Fixed
- **`Adafactor` BF16 NaNs on zero gradient rows/columns and unrouted MoE experts.** Keeps factored optimizer state and second-moment math in `float32`, adds `eps1` to `grad_sq` per Shazeer & Stern (2018), and applies clamped `rsqrt()` separately to row and column factors so zero rows/columns or unrouted experts cannot trigger `0 * inf = NaN` (#59).
- **Empty FSDP shard and optimizer group guards.** Skips empty parameter shards (`p.numel() == 0`) in `Adafactor.step()` and `Muon.step()`, omits empty decay/no-decay parameter groups in `_create_optimizer()`, and avoids `fused=True` on CPU tensors (#59).

## [2.2.0] - 2026-12-24

### Added
- **Length-grouped batching and parallel tokenization.** `TrainingConfig.group_by_length` (default `False`) enables `LengthGroupedSampler` (`grimoire.data.LengthGroupedSampler`) for SFT, KTO, GRPO, and preference datasets, placing the longest batch first to surface OOMs on step 1 while shuffling remaining batch order each epoch. YAML `dataset.tokenize` specs now also accept `num_proc` for parallel `dataset.map` preprocessing (#56).

### Changed
- **Over-long prompts now keep their END, not their start.** `max_prompt_length` truncation in `encode_prompt_response` (and so `tokenize_sft`, `tokenize_preference`, `tokenize_kto`) and in `tokenize_grpo` used to keep `prompt_ids[:max_prompt_length]`. For chat-formatted and agent data the end of the prompt is what the response answers — the latest user turn, tool results, and the assistant generation header — so right-truncation trained the model on a system prompt followed by a reply to a question it never saw, with no warning. The default is now `prompt_truncation="keep_end"`, which drops tokens from the front and preserves a leading BOS (the same default as TRL's `truncation_mode="keep_end"`). Pass `prompt_truncation="keep_start"` to any of these functions (or in a YAML `tokenize:` spec) for the old behavior. The helper is exported as `grimoire.data.truncate_prompt_ids` (#47).
- **Fused Triton FP4/FP8 dequantization, MoE scatter/schedule, and chunked attention.** `grimoire/quantized.py` adds lazy-compiled Triton kernels for block-scaled FP4/FP8 dequantization (with cached float32 LUTs and UE8M0 scale support across Ampere/Hopper/Blackwell, plus a faster LUT-based PyTorch fallback), replaces MoE `[N*K, H]` scatter+sum with `index_add`, and shares one `_ExpertSchedule` across projections and backwards. `grimoire/attention.py` pre-scales queries and drops the redundant max-subtraction pass before softmax (#53).
- **Triton selective log-softmax and zero-copy multi-GPU fused log-probs.** `fused_per_token_logps` now uses lazy Triton online-logsumexp forward/backward kernels on CUDA (eliminating the `[chunk, vocab]` log-probs allocation, reusing logits storage in-place when no post-head logit transform is active, and falling back cleanly on CPU or when Triton is unavailable). Under multi-GPU `device_map`, captured decoder hidden states stay on the decoder's device and only 1-D per-token scalars move to `labels.device`. The decoder capture hook is now persistent (weak-keyed per decoder) for `torch.compile` stability (#54).
- **Faster optimizers, batched metric syncs, and dynamic `torch.compile`.** `Adafactor.step()` is now sync-free on GPU; `Muon._newton_schulz_5` runs in `bfloat16` with `torch.addmm` on bf16-capable CUDA GPUs (keeping fp32 on CPU and non-bf16 GPUs); `torch.compile` passes `dynamic=True` to avoid recompile storms across varying sequence lengths; and offline/online losses batch per-step `.item()` GPU-to-CPU syncs into a single `torch.stack(...).tolist()` call (#55, #56).
- **Reduced padding and skipped dead rows in caching and online RL.** `cache_reference_log_probs` now iterates longest-first and scatters results back into original dataset order; `tokenize_preference` encodes each prompt once per pair instead of twice; and `GRPO`, `RLOO`, `OnlineDPO`, and `RAFT` skip masked-out rows in reference and policy passes, trim trailing all-pad completion columns, and decode unique prompts once (#56).

### Fixed
- **ORPO `bfloat16` NaN gradients in `_log1mexp`.** On short high-confidence completions where `exp(x)` rounds to `1.0` in `bfloat16`, `torch.where`'s inactive branch produced `0 * inf = NaN` in backward and corrupted trainable weights on the next optimizer step. `_log1mexp` now upcasts to `float32` (preserving `float64`), clamps `max=-1e-7`, and uses a double-`torch.where` guard so neither branch ever evaluates `log(0)` (#57).
- **DDP and `torch.compile` wrapper unwrapping.** Unwraps `.module` / `._orig_mod` when toggling gradient checkpointing in `evaluate()` and `_disable_grad_checkpointing`, and when checking `disable_adapter()` for PEFT reference passes in `DPOLoss`, `IPOLoss`, `KTOLoss`, and online RL (#54, #55, #56).

## [2.1.3] - 2026-10-18

### Fixed
- **Fused log-probs on multi-GPU `device_map` after 2.1.2.** The decoder hook added in 2.1.2 returned the final hidden state on the decoder's own device (the last GPU) while labels stay on the input device, so the label gather failed with `indices should be either on cpu or on the same device as the indexed tensor`. The captured state is moved to the input device, as `output_hidden_states` was (#52). 2.1.2 users with models split across GPUs should upgrade.

## [2.1.2] - 2026-10-18

### Fixed
- **Fused log-probs no longer keep every layer's hidden states.** The fused path read the final hidden state via `output_hidden_states=True`, which keeps all layers' states alive; under accelerate's mixed precision they are also copied to fp32. On DeepSeek-V4 (4 hyper-connection streams, 44 layers) that ran 2xH200 out of memory on ~7k-token DPO pairs. The decoder's final state is now captured with a forward hook, falling back to `output_hidden_states` for models without `get_decoder()` (#51).

## [2.1.1] - 2026-10-18

### Fixed
- **Fused log-probs on multi-GPU `device_map`.** When a model is split across GPUs (e.g. `device_map="auto"`), its outputs return on the input device while the lm_head runs on the last GPU. The fused path's parity check and per-chunk label gather then mixed tensors from two devices and raised `Expected all tensors to be on the same device`, so DPO/SFT with `fused=True` failed on the first batch. Labels are now gathered on the head's device and only the per-token values move back (#50).

## [2.1.0] - 2026-10-17

### Added
- **LoRA on native FP8/FP4 checkpoints.** Models loaded with transformers' fine-grained FP8 quantization (e.g. DeepSeek-V4: FP8 linears, FP4 routed experts) can now be LoRA-trained without dequantizing. The FP8/FP4 kernels have no backward, so `grimoire/quantized.py` wraps each frozen quantized matmul: forward runs the original kernel, backward dequantizes that one weight on the fly to compute the activation gradient. Memory stays at the quantized size. The trainer enables this automatically when such modules are present and moves LoRA weights that PEFT had cast to the FP8 base dtype back to bf16.
- **Grouped routed experts for quantized MoE training.** Instead of transformers' eager per-expert loop (hundreds of small kernel launches per MoE layer, run three times per step under gradient checkpointing), token-expert pairs are sorted by expert and each projection runs as one fused grouped FP8/FP4 matmul. The backward dequantizes 32 experts at a time and uses one grouped bf16 matmul per chunk (`torch._grouped_mm`, with a per-expert fallback). It also runs in no-grad passes, such as DPO reference forwards.
- **Chunked eager attention for eager-only models (DeepSeek-V4).** DSV4 attention (sliding window, compressed KV with a block bias, sink logits) is eager-only in transformers. It materializes the full heads x seq x kv logits several times per layer, which ran out of memory on 6k-token rows. `grimoire/attention.py` registers a `grimoire_chunked` attention implementation with the same math, computed in checkpointed query blocks. Shared KV heads are broadcast instead of repeated. The trainer enables it automatically for `deepseek_v4`. Other models are left alone.

### Changed
- **4-bit/8-bit QLoRA no longer upcasts embeddings and `lm_head` to fp32 by default.** bitsandbytes only quantizes `nn.Linear` layers — `embed_tokens` and `lm_head` always stay in half precision — and peft's `prepare_model_for_kbit_training` then upcast every one of those non-quantized params to fp32. On a 128k+-vocab model that's ~1B params doubled (≈4 GB of extra VRAM), making 4-bit loads look like the full weights were still resident. The trainer now defaults to a selective prep (`kbit_upcast="norms"` on `TrainingConfig`): only 1-D params (RMSNorm/LayerNorm weights, biases — a few MB) are upcast to fp32 for numerical stability, while embeddings and `lm_head` keep their loaded dtype. Set `kbit_upcast="all"` to restore peft's full-upcast behavior, or `"none"` to skip the upcast entirely.

### Notes
- On Blackwell GPUs (compute capability 10+), the grouped expert path skips the hub kernel's fused FP8/FP4 grouped matmul and uses dequant + grouped bf16 matmul. On a B200, the SM100 grouped MXFP kernel crashed with a CUDA misaligned-address error on long batches.

## [2.0.0] - 2026-07-13

### Added
- **Three new online methods on the `rollout` hook.** All share GRPO's rollout machinery (prompt-only data via `tokenize_grpo`/`GRPOCollator`, `reward_fn: (prompts, completions) -> list[float]`, same ZeRO-3 guard), each pairing it with a different loss:
  - **`RLOOMethod`** (`rloo`) — REINFORCE Leave-One-Out (arXiv:2402.14740). GRPO's rollout with a leave-one-out baseline instead of group z-scoring: `A_i = r_i - mean(r_j, j != i)`, no std normalization. Requires `num_generations >= 2`.
  - **`OnlineDPOMethod`** (`online_dpo`) — Online DPO (arXiv:2402.04792). Generates G completions per prompt, takes the best/worst by reward as (chosen, rejected), and applies the standard DPO loss — the preference pairs come from the current policy every step instead of a static dataset. Reward-tied pairs express no preference and are masked out of the loss (`tied_pairs` metric). Requires a reference policy (`ref_model` or PEFT `disable_adapter()`).
  - **`RAFTMethod`** (`raft`) — reward-ranked fine-tuning / best-of-N rejection sampling (arXiv:2304.06767). Keeps only the highest-reward completion per prompt and applies plain SFT loss to it. No reference model, no KL, minimal hyperparameters. Optional `min_reward` floor masks winners below it out of the loss (`filtered_winners` metric) so the policy never imitates the best of a bad group.
- **`OnlineMethod` base class** (`grimoire.losses.online`) holding the shared rollout building blocks — generation from left-padded prompts, post-EOS masking, reward scoring, frozen-reference log-probs — so a new online method only writes its `rollout()` experience-building and its loss.
- **GRPO bias-correction options:**
  - `scale_rewards=False` drops the per-group std normalization (Dr. GRPO, arXiv:2503.20783), avoiding the difficulty bias where near-uniform-reward groups get tiny advantages amplified.
  - `loss_type="dr_grpo"` aggregates per-token log-probs as `sum / max_new_tokens` instead of the per-sequence mean, removing the length bias that makes long wrong answers cheaper.
  - `dynamic_sampling=True` (DAPO, arXiv:2503.14476) masks zero-variance groups (all completions got the same reward → zero advantage) out of the loss average so they don't dilute the gradient.
- `"prompt"` tokenizer registry alias for `tokenize_grpo` — all online methods train from the same prompt-only format.
- **Per-row metadata passthrough for correctness rewards.** `tokenize_grpo(metadata_fields=[...])` copies named dataset columns through untokenized; `GRPOCollator` gathers them into `batch["metadata"]` (a list of dicts, never tensorized); and every online method's rollout then calls the reward as `reward_fn(prompts, completions, metadata)` with entry i aligned to the completion's prompt (i // G). Batches without metadata keep the 2-arg call, so existing reward functions are unaffected. Use this to score against expected outputs or test specs instead of parsing them back out of the prompt string.
- **Online-method `rollout` hook.** The trainer now calls `loss_fn.rollout(model, batch)` before the loss on each step whenever the method defines it — turning a prompt-only batch into a scored *experience* batch (generate → reward → advantages). Offline losses don't define `rollout`, so their path is byte-for-byte unchanged. This makes online RL a first-class, explicit phase instead of something smuggled inside a loss's `__call__`, while sharing the entire training loop / checkpointing / multi-GPU machinery. A startup guard rejects online methods under DeepSpeed ZeRO-3 (generation needs whole weights) with a clear error.
- **Fused chunked linear+loss path** (`fused=True`, on by default in every logits-based loss: SFT, ORPO, DPO, SimPO, KTO, CPO, IPO, GRPO). The model forward runs with `logits_to_keep=1` + `output_hidden_states=True`, and per-token log-probs are computed chunk-by-chunk from the final hidden states through the `lm_head` under activation checkpointing — the full `[batch, seq, vocab]` logits tensor is never materialized, in either the forward or backward pass. On large-vocab models (128k+) this tensor dominates preference-training memory (it's built for chosen+rejected in one pass and again for the reference model), so the fused path allows substantially larger batches. Only response tokens are pushed through the `lm_head`; prompt and padding positions never get logits at all. Reference-model passes and `cache_reference_log_probs()` use the same path. Models declaring post-head logit transforms (`final_logit_softcapping`, `logit_scale`, `logits_scaling`) have them replayed. Falls back silently to the full-logits path for models without `logits_to_keep`/`get_output_embeddings()` support — numerics are identical either way.
- `forward_per_token_logps()`, `fused_per_token_logps()`, `per_token_logps_from_logits()`, and `masked_avg_logps()` helpers in `grimoire.losses.utils` for custom losses that want the same memory profile.
- Fused-path guard rails: a first-batch parity self-check compares the replayed `lm_head` (+ declared post-head transform) against the model's own trimmed logits from the same forward and permanently falls back with a warning on mismatch, so an unknown architecture can be slower but never silently wrong; sharded-parameter setups (FSDP, DeepSpeed ZeRO-3, DTensor) are detected and use the full-logits path, since the `lm_head` cannot be called outside the wrapped forward; head chunks run under autocast when hidden states are half-precision and the head weights are fp32, matching mixed-precision numerics and tensor-core speed; the forward's retained per-layer hidden states are released before the chunked computation begins.

### Changed
- **`GRPOLoss` → `GRPOMethod`, restructured into two phases.** GRPO no longer does generation inside a loss `__call__`. The online work (generate, decode, reward, group-relative advantages, frozen-reference pass) moved into `rollout(model, batch)`, which the trainer calls before the loss; `__call__` is now a pure loss over the resulting experience batch, structurally like the offline losses. **Breaking:** import `GRPOMethod` (not `GRPOLoss`) from `grimoire` / `grimoire.losses`; the `grpo` registry key is unchanged. Behavior and loss values are unchanged.
- Reference-model losses (DPO, IPO, KTO, GRPO) now run the frozen reference forward BEFORE the policy forward. The reference pass carries no gradients, so computing it first means its activations never coexist with the policy's retained autograd graph — peak memory drops by roughly the reference pass's footprint. Loss values are unchanged (the two passes are independent).
- GRPO passes `use_cache=True` explicitly to `model.generate()`. The trainer sets `model.config.use_cache = False` for training, and if generation ever inherited that, every new token would recompute the full prefix (quadratic decoding).

## [1.2.0] - 2026-05-20

### Added
- **`eval_batch_size`** config field (`Optional[int]`, defaults to `None` → falls back to `batch_size`). Decouples evaluation batch size from training; eval has no optimizer state and grad-checkpointing is disabled during `evaluate()`, so it can typically run much larger batches than training. Backwards-compatible: setting `None` preserves prior behavior.

### Fixed
- **Sample-weighted eval averaging**: `eval/loss` now aggregates by sample count rather than batch count, so the reported number is invariant to `eval_batch_size`. Previously a ragged final batch (under `drop_last=False`) would slightly bias the mean; runs with different eval batch sizes were not directly comparable.

## [1.1.1] - 2026-05-18

### Added
- **`tqdm` progress bar in `evaluate()`** with `desc="Evaluating"`, `disable` on non-main processes, `leave=False`. Long held-out evals (especially in VLM / large-corpus settings) are no longer silent; the postfix surfaces the running loss.

## [1.0.0] - 2026-03-15

### Added
- `GrimoireTrainer` — single training loop with pluggable loss functions
- `TrainingConfig` dataclass for all training hyperparameters
- `TrainerCallback` base class for custom hooks
- Loss functions: SFT, ORPO, DPO, SimPO, KTO, CPO, IPO, GRPO
- Data collators and tokenization for SFT, preference, KTO, and GRPO formats
- `cache_reference_log_probs()` utility for offline reference model computation
- Multi-GPU, DeepSpeed, and FSDP support via `accelerate`
- LoRA support via `peft`
- Gradient checkpointing with `use_reentrant=False`
- Optional bitsandbytes quantization and wandb logging
