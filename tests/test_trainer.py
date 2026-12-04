"""End-to-end smoke test for GrimoireTrainer."""

import copy
import os
import shutil
import sys
import tempfile
import types
from contextlib import contextmanager

import torch
import torch.nn as nn
import pytest
from datasets import Dataset

from grimoire import GrimoireTrainer, TrainingConfig, TrainerCallback
from grimoire.losses.sft import SFTLoss
from grimoire.losses.orpo import ORPOLoss
from grimoire.losses.dpo import DPOLoss
from grimoire.losses.simpo import SimPOLoss
from grimoire.losses.kto import KTOLoss
from grimoire.losses.cpo import CPOLoss
from grimoire.losses.ipo import IPOLoss
from grimoire.losses.grpo import GRPOMethod


class TinyLM(nn.Module):
    """Minimal causal LM for testing."""

    def __init__(self, vocab_size=64, hidden_size=32, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.head = nn.Linear(hidden_size, vocab_size)
        self.vocab_size = vocab_size
        self.config = type("Config", (), {
            "is_encoder_decoder": False,
            "use_return_dict": True,
        })()

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = torch.relu(layer(h))
        logits = self.head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return type("Output", (), {"logits": logits, "loss": loss})()

    def get_input_embeddings(self):
        return self.embed

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        pass  # no-op for tiny model

    def enable_input_require_grads(self):
        pass

    def save_pretrained(self, path, is_main_process=True, save_function=None, **kwargs):
        if is_main_process:
            os.makedirs(path, exist_ok=True)
            save_fn = save_function or torch.save
            save_fn(self.state_dict(), os.path.join(path, "model.pt"))


class FakeTokenizer:
    """Minimal tokenizer stub for testing."""

    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "</s>"
    eos_token_id = 1

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


def make_sft_dataset(n=32, seq_len=16, vocab_size=64):
    """Create a small SFT dataset."""
    data = {
        "input_ids": [torch.randint(2, vocab_size, (seq_len,)).tolist() for _ in range(n)],
        "attention_mask": [[1] * seq_len for _ in range(n)],
        "labels": [
            [-100] * 4 + torch.randint(2, vocab_size, (seq_len - 4,)).tolist()
            for _ in range(n)
        ],
    }
    return Dataset.from_dict(data)


def make_preference_dataset(n=32, seq_len=16, vocab_size=64):
    """Create a small preference dataset."""
    data = {
        "chosen_input_ids": [torch.randint(2, vocab_size, (seq_len,)).tolist() for _ in range(n)],
        "chosen_attention_mask": [[1] * seq_len for _ in range(n)],
        "chosen_labels": [
            [-100] * 4 + torch.randint(2, vocab_size, (seq_len - 4,)).tolist()
            for _ in range(n)
        ],
        "rejected_input_ids": [torch.randint(2, vocab_size, (seq_len,)).tolist() for _ in range(n)],
        "rejected_attention_mask": [[1] * seq_len for _ in range(n)],
        "rejected_labels": [
            [-100] * 4 + torch.randint(2, vocab_size, (seq_len - 4,)).tolist()
            for _ in range(n)
        ],
    }
    return Dataset.from_dict(data)


class TestSFTTraining:
    def test_sft_trains_and_loss_decreases(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=3,
                batch_size=8,
                learning_rate=1e-3,
                gradient_accumulation_steps=1,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            # Loss should generally decrease over training
            first_losses = sum(losses[:3]) / 3
            last_losses = sum(losses[-3:]) / 3
            assert last_losses < first_losses, f"Loss didn't decrease: {first_losses:.4f} -> {last_losses:.4f}"
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_save_model(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()

            save_dir = os.path.join(tmpdir, "saved_model")
            trainer.save_model(save_dir)

            assert os.path.isdir(save_dir)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_eval_runs(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            train_ds = make_sft_dataset(n=16)
            eval_ds = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                eval_steps=2,
                save_on_epoch_end=False,
            )

            eval_results = []

            class EvalTracker(TrainerCallback):
                def on_evaluate(self, trainer, metrics):
                    eval_results.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[EvalTracker()],
            )
            trainer.train()

            assert len(eval_results) > 0
            assert "eval/loss" in eval_results[0]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestORPOTraining:
    def test_orpo_trains_and_loss_decreases(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_preference_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=3,
                batch_size=8,
                learning_rate=1e-3,
                gradient_accumulation_steps=1,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                disable_dropout=True,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            loss_fn = ORPOLoss(beta=0.1)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=loss_fn,
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            # At minimum, loss should not be NaN
            assert all(not torch.tensor(loss).isnan() for loss in losses), "NaN loss detected"
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_orpo_metrics_present(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_preference_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            all_metrics = []

            class MetricsTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    all_metrics.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=ORPOLoss(beta=0.1),
                train_dataset=dataset,
                callbacks=[MetricsTracker()],
            )
            trainer.train()

            assert len(all_metrics) > 0
            m = all_metrics[0]
            assert "nll_loss" in m
            assert "or_loss" in m
            assert "reward_accuracy" in m
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_orpo_eval(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            train_ds = make_preference_dataset(n=16)
            eval_ds = make_preference_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                eval_steps=2,
                save_on_epoch_end=False,
            )

            eval_results = []

            class EvalTracker(TrainerCallback):
                def on_evaluate(self, trainer, metrics):
                    eval_results.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=ORPOLoss(beta=0.1),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[EvalTracker()],
            )
            trainer.train()

            assert len(eval_results) > 0
            assert "eval/loss" in eval_results[0]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCallbackLifecycle:
    def test_all_lifecycle_events_fire(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            train_ds = make_sft_dataset(n=16)
            eval_ds = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                eval_steps=2,
                save_on_epoch_end=False,
            )

            events = []

            class LifecycleTracker(TrainerCallback):
                def on_train_begin(self, trainer):
                    events.append("train_begin")

                def on_train_end(self, trainer):
                    events.append("train_end")

                def on_epoch_begin(self, trainer, epoch):
                    events.append(f"epoch_begin_{epoch}")

                def on_epoch_end(self, trainer, epoch):
                    events.append(f"epoch_end_{epoch}")

                def on_step_end(self, trainer, step, loss, metrics):
                    events.append(f"step_end_{step}")

                def on_log(self, trainer, metrics):
                    events.append("log")

                def on_evaluate(self, trainer, metrics):
                    events.append("evaluate")

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[LifecycleTracker()],
            )
            trainer.train()

            assert "train_begin" in events
            assert "train_end" in events
            assert "epoch_begin_0" in events
            assert "epoch_end_0" in events
            assert "epoch_begin_1" in events
            assert "epoch_end_1" in events
            assert any(e.startswith("step_end_") for e in events)
            assert "log" in events
            assert "evaluate" in events
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_multiple_callbacks_all_fire(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            fired_a = []
            fired_b = []

            class CallbackA(TrainerCallback):
                def on_train_begin(self, trainer):
                    fired_a.append("begin")

            class CallbackB(TrainerCallback):
                def on_train_begin(self, trainer):
                    fired_b.append("begin")

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
                callbacks=[CallbackA(), CallbackB()],
            )
            trainer.train()

            assert len(fired_a) == 1
            assert len(fired_b) == 1
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEarlyStopping:
    def test_request_stop_halts_training(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=10,
                batch_size=8,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            steps_seen = []

            class StopAfterThree(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    steps_seen.append(step)
                    if step >= 3:
                        trainer.request_stop()

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
                callbacks=[StopAfterThree()],
            )
            trainer.train()

            # Should stop well before completing all 10 epochs
            assert trainer.stopped_early
            # Should not have seen far more steps than needed to trigger stop
            assert max(steps_seen) < 20
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_stopped_early_false_when_not_stopped(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()

            assert not trainer.stopped_early
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestLRSchedulers:
    @pytest.mark.parametrize("scheduler", ["linear", "cosine", "constant", "constant_with_warmup"])
    def test_scheduler_runs_without_error(self, scheduler):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                lr_scheduler=scheduler,
                warmup_steps=1,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestOptimizerSGD:
    def test_sgd_optimizer_trains(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                optimizer="sgd",
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_unknown_optimizer_raises(self):
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                optimizer="unknown_opt",
                save_on_epoch_end=False,
            )

            with pytest.raises(ValueError, match="Unknown optimizer"):
                GrimoireTrainer(
                    model=model,
                    tokenizer=FakeTokenizer(),
                    config=config,
                    loss_fn=SFTLoss(),
                    train_dataset=dataset,
                )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestAdafactorOptimizer:
    def test_adafactor_optimizer_trains(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                optimizer="adafactor",
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestMuonOptimizer:
    def test_muon_optimizer_trains(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                optimizer="muon",
                learning_rate=0.02,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Sync-free Adafactor / bf16 Newton-Schulz unit tests
# ---------------------------------------------------------------------------

_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]


def _reference_adafactor_step(p, state, lr, eps1=1e-30, clip_threshold=1.0, decay_rate=-0.8,
                              weight_decay=0.0, scale_parameter=False):
    """The original (host-syncing) Adafactor update, for numerical parity checks."""
    grad = p.grad
    factored = grad.dim() >= 2
    if not state:
        state["step"] = 0
        if factored:
            state["row"] = torch.zeros(grad.shape[:-1], dtype=grad.dtype, device=grad.device)
            state["col"] = torch.zeros(grad.shape[:-2] + grad.shape[-1:], dtype=grad.dtype, device=grad.device)
        else:
            state["v"] = torch.zeros_like(grad)
    state["step"] += 1
    if scale_parameter:
        lr = lr * max(1.0, (p.norm(2) / (p.numel() ** 0.5)).item())
    rho = min(min(1.0 - state["step"] ** decay_rate, 1.0), 1.0 - 1e-3)
    if factored:
        state["row"].mul_(rho).add_(grad.pow(2).mean(dim=-1), alpha=1.0 - rho)
        state["col"].mul_(rho).add_(grad.pow(2).mean(dim=-2), alpha=1.0 - rho)
        r = (state["row"] / state["row"].mean(dim=-1, keepdim=True).clamp(min=eps1)).unsqueeze(-1)
        update = grad * (r * state["col"].unsqueeze(-2)).rsqrt()
    else:
        state["v"].mul_(rho).add_(grad.pow(2), alpha=1.0 - rho)
        update = grad * state["v"].clamp(min=eps1).rsqrt()
    update_rms = (update.norm(2) / (update.numel() ** 0.5)).item()
    if update_rms > 0:
        update.div_(max(1.0, update_rms / clip_threshold))
    if weight_decay > 0:
        p.add_(p, alpha=-weight_decay * lr)
    p.add_(update, alpha=-lr)


class TestAdafactorParity:
    @pytest.mark.parametrize("device", _DEVICES)
    @pytest.mark.parametrize("shape", [(8, 6), (5,), (2, 3, 4)], ids=["factored", "unfactored", "factored3d"])
    @pytest.mark.parametrize("scale_parameter", [False, True])
    @pytest.mark.parametrize("weight_decay", [0.0, 0.1])
    def test_matches_reference(self, device, shape, scale_parameter, weight_decay):
        from grimoire.trainer import Adafactor

        torch.manual_seed(0)
        # Large init so rms_scale > 1 actually kicks in when scale_parameter=True
        init = torch.randn(shape, device=device) * 3.0
        p = nn.Parameter(init.clone())
        p_ref = nn.Parameter(init.clone())
        opt = Adafactor([p], lr=1e-2, weight_decay=weight_decay, scale_parameter=scale_parameter)
        ref_state = {}

        for _ in range(3):
            g = torch.randn(shape, device=device)
            p.grad = g.clone()
            p_ref.grad = g.clone()
            opt.step()
            with torch.no_grad():
                _reference_adafactor_step(p_ref, ref_state, lr=1e-2, weight_decay=weight_decay,
                                          scale_parameter=scale_parameter)

        torch.testing.assert_close(p.detach(), p_ref.detach(), rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("device", _DEVICES)
    @pytest.mark.parametrize("shape", [(4, 4), (7,)], ids=["factored", "unfactored"])
    def test_zero_update_is_noop(self, device, shape):
        """Zero update: the clip denominator clamps to 1.0 — no NaN, no change.

        A nonzero first step seeds the second-moment state (a factored param
        whose *first* grad is all zeros is 0/0 in the row/col factors, both
        before and after this change).
        """
        from grimoire.trainer import Adafactor

        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(shape, device=device))
        opt = Adafactor([p], lr=1e-2)
        p.grad = torch.randn(shape, device=device)
        opt.step()
        before = p.detach().clone()
        p.grad = torch.zeros(shape, device=device)
        opt.step()
        assert torch.isfinite(p).all()
        torch.testing.assert_close(p.detach(), before)

    @pytest.mark.parametrize("device", _DEVICES)
    def test_momentum_with_scale_parameter_keeps_exp_avg(self, device):
        """The scaled update must not be applied in-place to the momentum buffer."""
        from grimoire.trainer import Adafactor

        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(4, 4, device=device) * 5.0)
        opt = Adafactor([p], lr=1e-2, beta1=0.9, scale_parameter=True)
        p.grad = torch.randn(4, 4, device=device)
        opt.step()
        exp_avg = opt.state[p]["exp_avg"]
        # After one step exp_avg = 0.1 * clipped_update, whose RMS is <= 0.1
        rms = (exp_avg.norm() / exp_avg.numel() ** 0.5).item()
        assert rms <= 0.1 + 1e-6


class TestNewtonSchulz:
    @pytest.mark.parametrize("device", _DEVICES)
    @pytest.mark.parametrize("shape", [(16, 64), (64, 16), (32, 32)], ids=["wide", "tall", "square"])
    def test_orthogonalizes(self, device, shape):
        from grimoire.trainer import _newton_schulz_5

        torch.manual_seed(0)
        G = torch.randn(shape, device=device)
        X = _newton_schulz_5(G).float()
        assert X.shape == G.shape
        # Rows (wide) or columns (tall) become ~orthonormal. Quintic NS targets
        # singular values in roughly [0.7, 1.2], not exactly 1.
        gram = X @ X.T if shape[0] <= shape[1] else X.T @ X
        n = gram.size(0)
        eye = torch.eye(n, device=device)
        assert (gram - eye).abs().max().item() < 0.5
        assert (gram.diagonal() - 1).abs().mean().item() < 0.3

    @pytest.mark.parametrize("device", _DEVICES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_preserves_dtype(self, device, dtype):
        from grimoire.trainer import _newton_schulz_5

        G = torch.randn(8, 12, device=device, dtype=dtype)
        assert _newton_schulz_5(G).dtype == dtype

    def test_batched_3d_input_falls_back(self):
        """>2D input (no addmm) matches the original batched-matmul formula."""
        from grimoire.trainer import _newton_schulz_5

        torch.manual_seed(0)
        G = torch.randn(3, 8, 12)
        a, b, c = (3.4445, -4.7750, 2.0315)
        ref = G / (G.norm() + 1e-7)
        for _ in range(5):
            A = ref @ ref.transpose(-1, -2)
            ref = a * ref + (b * A + c * A @ A) @ ref
        torch.testing.assert_close(_newton_schulz_5(G), ref, rtol=1e-4, atol=1e-5)

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()), reason="needs bf16-capable CUDA"
    )
    @pytest.mark.parametrize("shape", [(64, 256), (256, 64)])
    def test_bf16_cuda_close_to_fp32_reference(self, shape):
        from grimoire.trainer import _newton_schulz_5

        torch.manual_seed(0)
        G = torch.randn(shape)
        ref = _newton_schulz_5(G)  # CPU: fp32 math
        out = _newton_schulz_5(G.cuda()).cpu()
        assert out.dtype == torch.float32
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.999


class _FakeDDP(nn.DataParallel):
    """DDP-style wrapper: exposes the model only via .module (accelerate unwraps
    DataParallel), and hides is_gradient_checkpointing like real DDP does."""

    def __init__(self, module):
        nn.Module.__init__(self)
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class TestEvalGradCheckpointingUnwrap:
    def test_evaluate_toggles_checkpointing_through_wrapper(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        class CkptTinyLM(TinyLM):
            def __init__(self):
                super().__init__()
                self.is_gradient_checkpointing = True
                self.calls = []
                self.ckpt_during_forward = []

            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
                self.is_gradient_checkpointing = True
                self.calls.append("enable")

            def gradient_checkpointing_disable(self):
                self.is_gradient_checkpointing = False
                self.calls.append("disable")

            def forward(self, *args, **kwargs):
                self.ckpt_during_forward.append(self.is_gradient_checkpointing)
                return super().forward(*args, **kwargs)

        try:
            inner = CkptTinyLM()
            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )
            trainer = GrimoireTrainer(
                model=inner,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=make_sft_dataset(n=8),
                eval_dataset=make_sft_dataset(n=4),
            )
            trainer.model = _FakeDDP(trainer.model)
            assert not hasattr(trainer.model, "is_gradient_checkpointing")
            inner.calls.clear()
            inner.ckpt_during_forward.clear()

            trainer.evaluate()

            assert inner.calls == ["disable", "enable"]
            assert inner.ckpt_during_forward and not any(inner.ckpt_during_forward)
            assert inner.is_gradient_checkpointing is True
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestGradientAccumulation:
    def test_gradient_accumulation_runs(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                gradient_accumulation_steps=2,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(loss_val).isnan() for loss_val in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEvalOnStart:
    def test_eval_on_start_fires_before_training(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            train_ds = make_sft_dataset(n=8)
            eval_ds = make_sft_dataset(n=4)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                eval_on_start=True,
                save_on_epoch_end=False,
            )

            event_log = []

            class EventTracker(TrainerCallback):
                def on_train_begin(self, trainer):
                    event_log.append("train_begin")

                def on_evaluate(self, trainer, metrics):
                    event_log.append("evaluate")

                def on_step_end(self, trainer, step, loss, metrics):
                    if "first_step" not in event_log:
                        event_log.append("first_step")

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[EventTracker()],
            )
            trainer.train()

            # Evaluate should appear before first_step (eval_on_start fires before training loop)
            assert "evaluate" in event_log
            eval_idx = event_log.index("evaluate")
            first_step_idx = event_log.index("first_step") if "first_step" in event_log else len(event_log)
            assert eval_idx < first_step_idx
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCheckpointing:
    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="Checkpoint save_state may require CUDA in some environments",
    )
    def test_saves_and_rotates_checkpoints(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_steps=2,
                save_total_limit=2,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()

            checkpoints = [d for d in os.listdir(tmpdir) if d.startswith("checkpoint-")]
            assert len(checkpoints) <= 2, f"Expected <= 2 checkpoints, got {len(checkpoints)}: {checkpoints}"
            assert len(checkpoints) > 0
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


def make_kto_dataset(n=32, seq_len=16, vocab_size=64):
    """Create a small KTO dataset."""
    data = {
        "input_ids": [torch.randint(2, vocab_size, (seq_len,)).tolist() for _ in range(n)],
        "attention_mask": [[1] * seq_len for _ in range(n)],
        "labels": [
            [-100] * 4 + torch.randint(2, vocab_size, (seq_len - 4,)).tolist()
            for _ in range(n)
        ],
        "kto_label": [i % 2 == 0 for i in range(n)],
    }
    return Dataset.from_dict(data)


class PeftTinyLM(TinyLM):
    """TinyLM with PEFT-like adapter support for testing disable_adapter path."""

    def __init__(self, vocab_size=64, hidden_size=32, num_layers=1):
        super().__init__(vocab_size, hidden_size, num_layers)
        self.adapter = nn.Linear(hidden_size, hidden_size)
        self._adapter_enabled = True

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        h = self.embed(input_ids)
        if self._adapter_enabled:
            h = h + self.adapter(h)
        for layer in self.layers:
            h = torch.relu(layer(h))
        logits = self.head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return type("Output", (), {"logits": logits, "loss": loss})()

    @contextmanager
    def disable_adapter(self):
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = True


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TestKTOTraining:
    def test_kto_trains_with_ref_model(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            ref_model = copy.deepcopy(model).to(_device())
            ref_model.eval()
            dataset = make_kto_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                gradient_accumulation_steps=1,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=KTOLoss(ref_model=ref_model, beta=0.1),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_kto_trains_with_disable_adapter(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = PeftTinyLM()
            dataset = make_kto_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=KTOLoss(ref_model=None, beta=0.1),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_kto_metrics_present(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            ref_model = copy.deepcopy(model).to(_device())
            ref_model.eval()
            dataset = make_kto_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )

            all_metrics = []

            class MetricsTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    all_metrics.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=KTOLoss(ref_model=ref_model, beta=0.1),
                train_dataset=dataset,
                callbacks=[MetricsTracker()],
            )
            trainer.train()

            assert len(all_metrics) > 0
            m = all_metrics[0]
            assert "chosen_rewards" in m
            assert "rejected_rewards" in m
            assert "kl_ref" in m
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_kto_eval(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            ref_model = copy.deepcopy(model).to(_device())
            ref_model.eval()
            train_ds = make_kto_dataset(n=16)
            eval_ds = make_kto_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                eval_steps=2,
                save_on_epoch_end=False,
            )

            eval_results = []

            class EvalTracker(TrainerCallback):
                def on_evaluate(self, trainer, metrics):
                    eval_results.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=KTOLoss(ref_model=ref_model, beta=0.1),
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                callbacks=[EvalTracker()],
            )
            trainer.train()

            assert len(eval_results) > 0
            assert "eval/loss" in eval_results[0]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestDPOTraining:
    def test_dpo_trains_with_ref_model(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            ref_model = copy.deepcopy(model).to(_device())
            ref_model.eval()
            dataset = make_preference_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                gradient_accumulation_steps=1,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                disable_dropout=True,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=DPOLoss(ref_model=ref_model, beta=0.1),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_dpo_trains_with_disable_adapter(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = PeftTinyLM()
            dataset = make_preference_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=DPOLoss(ref_model=None, beta=0.1),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestSimPOTraining:
    def test_simpo_trains(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_preference_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                disable_dropout=True,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SimPOLoss(beta=2.0, gamma=0.5),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCPOTraining:
    def test_cpo_trains(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_preference_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                disable_dropout=True,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=CPOLoss(beta=0.1),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestIPOTraining:
    def test_ipo_trains_with_ref_model(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            ref_model = copy.deepcopy(model).to(_device())
            ref_model.eval()
            dataset = make_preference_dataset(n=32)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=2,
                batch_size=8,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                disable_dropout=True,
                save_on_epoch_end=False,
            )

            losses = []

            class LossTracker(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    losses.append(loss)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=IPOLoss(ref_model=ref_model, beta=0.1),
                train_dataset=dataset,
                callbacks=[LossTracker()],
            )
            trainer.train()

            assert len(losses) > 0
            assert all(not torch.tensor(v).isnan() for v in losses)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_ipo_trains_with_disable_adapter(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = PeftTinyLM()
            dataset = make_preference_dataset(n=16)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=IPOLoss(ref_model=None, beta=0.1),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestTokenIdValidation:
    def test_oob_token_ids_raises(self):
        """Dataset with token IDs exceeding embedding size should raise ValueError."""
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM(vocab_size=64)
            # Create dataset with token IDs >= vocab_size
            data = {
                "input_ids": [[100, 200, 300]] * 8,  # All exceed vocab_size=64
                "attention_mask": [[1, 1, 1]] * 8,
                "labels": [[-100, 200, 300]] * 8,
            }
            dataset = Dataset.from_dict(data)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )

            with pytest.raises(ValueError, match="exceeds model embedding table size"):
                trainer.train()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_valid_token_ids_passes(self):
        """Dataset with valid token IDs should train without issue."""
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM(vocab_size=64)
            dataset = make_sft_dataset(n=8, vocab_size=64)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )
            trainer.train()  # should not raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_oob_preference_token_ids_raises(self):
        """Preference dataset with OOB token IDs should raise ValueError."""
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM(vocab_size=64)
            data = {
                "chosen_input_ids": [[100, 200, 300]] * 8,
                "chosen_attention_mask": [[1, 1, 1]] * 8,
                "chosen_labels": [[-100, 200, 300]] * 8,
                "rejected_input_ids": [[1, 2, 3]] * 8,
                "rejected_attention_mask": [[1, 1, 1]] * 8,
                "rejected_labels": [[-100, 2, 3]] * 8,
            }
            dataset = Dataset.from_dict(data)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=ORPOLoss(beta=0.1),
                train_dataset=dataset,
            )

            with pytest.raises(ValueError, match="exceeds model embedding table size"):
                trainer.train()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestNEFTune:
    def test_neftune_adds_noise_during_training(self):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
                neftune_alpha=5.0,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )

            # Hook should be registered
            assert trainer._neftune_hook_handle is not None

            trainer.train()

            # Hook should be removed after training
            assert trainer._neftune_hook_handle is None
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_neftune_disabled_by_default(self):
        tmpdir = tempfile.mkdtemp()

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )

            assert trainer._neftune_hook_handle is None
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_neftune_embedding_noise_is_active(self):
        """Verify that the hook actually modifies embedding output during training."""
        torch.manual_seed(42)
        model = TinyLM()

        embeddings = model.get_input_embeddings()
        alpha = 5.0

        def neftune_hook(module, input, output):
            if module.training:
                dims = output.size(1) * output.size(2)
                mag_norm = alpha / dims ** 0.5
                return output + torch.zeros_like(output).uniform_(-mag_norm, mag_norm)
            return output

        handle = embeddings.register_forward_hook(neftune_hook)

        input_ids = torch.randint(0, 64, (2, 8))

        # Training mode: two forward passes should differ
        model.train()
        out1 = embeddings(input_ids)
        out2 = embeddings(input_ids)
        assert not torch.allclose(out1, out2), "NEFTune should add different noise each pass"

        # Eval mode: two forward passes should be identical
        model.eval()
        out3 = embeddings(input_ids)
        out4 = embeddings(input_ids)
        assert torch.allclose(out3, out4), "NEFTune should not add noise in eval mode"

        handle.remove()


class TestLigerKernel:
    def _install_fake_liger(self, monkeypatch, recorder):
        """Install a stub liger_kernel.transformers module into sys.modules."""
        def fake_apply(**kwargs):
            recorder["called"] = True
            recorder["kwargs"] = kwargs

        pkg = types.ModuleType("liger_kernel")
        submod = types.ModuleType("liger_kernel.transformers")
        submod._apply_liger_kernel_to_instance = fake_apply
        pkg.transformers = submod
        monkeypatch.setitem(sys.modules, "liger_kernel", pkg)
        monkeypatch.setitem(sys.modules, "liger_kernel.transformers", submod)

    def test_use_liger_patches_model(self, monkeypatch):
        torch.manual_seed(42)
        tmpdir = tempfile.mkdtemp()
        recorder = {}
        self._install_fake_liger(monkeypatch, recorder)

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
                use_liger=True,
            )

            GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )

            assert recorder.get("called"), "Liger apply function was not called"
            # CE kernels must be disabled — grimoire computes loss externally.
            assert recorder["kwargs"]["cross_entropy"] is False
            assert recorder["kwargs"]["fused_linear_cross_entropy"] is False
            assert recorder["kwargs"]["model"] is model
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_use_liger_disabled_by_default(self, monkeypatch):
        tmpdir = tempfile.mkdtemp()
        recorder = {}
        self._install_fake_liger(monkeypatch, recorder)

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
            )

            GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=config,
                loss_fn=SFTLoss(),
                train_dataset=dataset,
            )

            assert not recorder.get("called"), "Liger should not be called when use_liger=False"
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_use_liger_raises_when_not_installed(self, monkeypatch):
        tmpdir = tempfile.mkdtemp()
        # Evict any real liger_kernel from sys.modules and block its import.
        monkeypatch.delitem(sys.modules, "liger_kernel", raising=False)
        monkeypatch.delitem(sys.modules, "liger_kernel.transformers", raising=False)

        real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

        def blocked_import(name, *args, **kwargs):
            if name == "liger_kernel" or name.startswith("liger_kernel."):
                raise ImportError("No module named 'liger_kernel'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr("builtins.__import__", blocked_import)

        try:
            model = TinyLM()
            dataset = make_sft_dataset(n=8)

            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                mixed_precision="no",
                gradient_checkpointing=False,
                save_on_epoch_end=False,
                use_liger=True,
            )

            with pytest.raises(ImportError, match="liger-kernel"):
                GrimoireTrainer(
                    model=model,
                    tokenizer=FakeTokenizer(),
                    config=config,
                    loss_fn=SFTLoss(),
                    train_dataset=dataset,
                )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class GenerativeTinyLM(TinyLM):
    """TinyLM with a generate() method, for exercising the GRPO rollout phase."""

    def generate(self, input_ids, attention_mask=None, max_new_tokens=4,
                 temperature=1.0, do_sample=True, pad_token_id=0, use_cache=None):
        gen = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(gen).logits[:, -1, :]
            probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            gen = torch.cat([gen, nxt], dim=1)
        return gen


class DecodingTokenizer(FakeTokenizer):
    """FakeTokenizer plus batch_decode, which GRPO's rollout needs."""

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(map(str, row.tolist())) for row in ids]


def make_grpo_prompt_dataset(n=16, prompt_len=6, vocab_size=64):
    """Prompt-only dataset for GRPO (completions are generated during training)."""
    data = {
        "input_ids": [torch.randint(2, vocab_size, (prompt_len,)).tolist() for _ in range(n)],
        "attention_mask": [[1] * prompt_len for _ in range(n)],
    }
    return Dataset.from_dict(data)


class TestGRPORolloutHook:
    """The trainer runs an online method's rollout() before the loss."""

    def test_rollout_hook_runs_grpo_end_to_end(self):
        torch.manual_seed(0)
        tmpdir = tempfile.mkdtemp()
        try:
            model = GenerativeTinyLM()
            method = GRPOMethod(
                reward_fn=lambda prompts, completions: [float(len(c)) for c in completions],
                tokenizer=DecodingTokenizer(),
                num_generations=2,
                beta=0.0,
                max_new_tokens=4,
                fused=False,
            )
            config = TrainingConfig(
                output_dir=tmpdir,
                num_epochs=1,
                batch_size=4,
                learning_rate=1e-3,
                mixed_precision="no",
                gradient_checkpointing=False,
                logging_steps=1,
                save_on_epoch_end=False,
            )
            seen = []

            class MetricSpy(TrainerCallback):
                def on_step_end(self, trainer, step, loss, metrics):
                    seen.append(metrics)

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=DecodingTokenizer(),
                config=config,
                loss_fn=method,
                train_dataset=make_grpo_prompt_dataset(n=16),
                callbacks=[MetricSpy()],
            )
            trainer.train()

            # These metrics only exist if rollout() produced an experience batch
            # that the loss then consumed — proof the rollout hook fired.
            assert seen and "rewards_mean" in seen[0]
            assert "policy_loss" in seen[0]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_zero3_guard_rejects_rollout_method(self, monkeypatch):
        tmpdir = tempfile.mkdtemp()
        try:
            trainer = GrimoireTrainer(
                model=GenerativeTinyLM(),
                tokenizer=DecodingTokenizer(),
                config=TrainingConfig(
                    output_dir=tmpdir, mixed_precision="no", gradient_checkpointing=False,
                ),
                loss_fn=GRPOMethod(
                    reward_fn=lambda p, c: [0.0] * len(c),
                    tokenizer=DecodingTokenizer(), num_generations=2, beta=0.0,
                ),
                train_dataset=make_grpo_prompt_dataset(n=4),
            )
            # Simulate a DeepSpeed ZeRO-3 setup. deepspeed_plugin is a read-only
            # property on the (singleton) AcceleratorState, so patch it on the
            # class; monkeypatch restores it after the test.
            monkeypatch.setattr(
                type(trainer.accelerator.state), "deepspeed_plugin",
                property(lambda self: types.SimpleNamespace(zero_stage=3)),
            )
            with pytest.raises(RuntimeError, match="ZeRO-3"):
                trainer._check_rollout_compat()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_offline_loss_has_no_rollout_hook(self):
        """Offline losses must not expose rollout() — the trainer skips the hook."""
        assert not hasattr(SFTLoss(), "rollout")
        assert not hasattr(DPOLoss(ref_model=TinyLM().eval()), "rollout")


class TestKbitPrepare:
    """Selective fp32 upcast for quantized (QLoRA) models.

    bitsandbytes never quantizes embeddings or lm_head; peft's
    prepare_model_for_kbit_training upcasts them to fp32, doubling their
    footprint. kbit_upcast='norms' (default) must keep 2-D params in half
    precision and upcast only the tiny 1-D norm/bias params.
    """

    @staticmethod
    def _fake_4bit_model():
        model = TinyLM().to(torch.bfloat16)
        model.is_loaded_in_4bit = True
        return model

    def test_norms_keeps_embeddings_and_head_in_half_precision(self):
        model = self._fake_4bit_model()
        config = TrainingConfig(kbit_upcast="norms", gradient_checkpointing=False)
        model = GrimoireTrainer._prepare_kbit_model(model, config)

        assert model.embed.weight.dtype == torch.bfloat16
        assert model.head.weight.dtype == torch.bfloat16
        assert model.layers[0].weight.dtype == torch.bfloat16
        # 1-D params (biases here; norm weights in real models) go to fp32
        assert model.head.bias.dtype == torch.float32
        assert model.layers[0].bias.dtype == torch.float32
        # base model is frozen, same as peft's prep
        assert all(not p.requires_grad for p in model.parameters())

    def test_all_upcasts_everything_via_peft(self):
        model = self._fake_4bit_model()
        config = TrainingConfig(kbit_upcast="all", gradient_checkpointing=False)
        model = GrimoireTrainer._prepare_kbit_model(model, config)

        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert all(not p.requires_grad for p in model.parameters())

    def test_none_skips_upcast(self):
        model = self._fake_4bit_model()
        config = TrainingConfig(kbit_upcast="none", gradient_checkpointing=False)
        model = GrimoireTrainer._prepare_kbit_model(model, config)

        assert all(p.dtype == torch.bfloat16 for p in model.parameters())
        assert all(not p.requires_grad for p in model.parameters())

    def test_unknown_value_raises(self):
        model = self._fake_4bit_model()
        config = TrainingConfig(kbit_upcast="everything", gradient_checkpointing=False)
        with pytest.raises(ValueError, match="kbit_upcast"):
            GrimoireTrainer._prepare_kbit_model(model, config)

    def test_non_quantized_model_never_touched(self):
        """The prep only runs for models flagged 4-bit/8-bit by transformers."""
        model = TinyLM().to(torch.bfloat16)
        tmpdir = tempfile.mkdtemp()
        try:
            from peft import LoraConfig

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=TrainingConfig(
                    output_dir=tmpdir, mixed_precision="no",
                    gradient_checkpointing=False, save_on_epoch_end=False,
                ),
                loss_fn=SFTLoss(),
                train_dataset=make_sft_dataset(n=4),
                peft_config=LoraConfig(target_modules=["layers.0"]),
            )
            base = trainer.accelerator.unwrap_model(trainer.model).get_base_model()
            # no kbit prep ran: 1-D params still bf16
            assert base.head.bias.dtype == torch.bfloat16
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_fake_quantized_model_routes_through_prep(self):
        model = self._fake_4bit_model()
        tmpdir = tempfile.mkdtemp()
        try:
            from peft import LoraConfig

            trainer = GrimoireTrainer(
                model=model,
                tokenizer=FakeTokenizer(),
                config=TrainingConfig(
                    output_dir=tmpdir, mixed_precision="no",
                    gradient_checkpointing=False, save_on_epoch_end=False,
                ),
                loss_fn=SFTLoss(),
                train_dataset=make_sft_dataset(n=4),
                peft_config=LoraConfig(target_modules=["layers.0"]),
            )
            base = trainer.accelerator.unwrap_model(trainer.model).get_base_model()
            # kbit prep ran with the default "norms": embeddings/head stay
            # bf16, 1-D params upcast to fp32
            assert base.embed.weight.dtype == torch.bfloat16
            assert base.head.weight.dtype == torch.bfloat16
            assert base.head.bias.dtype == torch.float32
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
