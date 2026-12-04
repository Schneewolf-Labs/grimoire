"""Tests for the online-RL performance paths: unique-prompt decoding, wrapper
unwrapping for disable_adapter(), trailing-pad trimming, and skipping masked
rows (zero-variance groups / tied pairs / filtered winners) in the reference
and policy forwards — with exact loss parity against the unoptimized math."""

import os
import shutil
import tempfile
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from grimoire import GrimoireTrainer, TrainingConfig
from grimoire.data import LengthGroupedSampler
from grimoire.losses import GRPOMethod, OnlineDPOMethod, RAFTMethod, SFTLoss
from grimoire.losses.online import _trim_trailing_padding
from grimoire.losses.utils import forward_per_token_logps, masked_avg_logps

EOS = 1
PAD = 0


class ScriptedLM(nn.Module):
    """Causal toy LM whose generate() returns scripted completions.

    forward() records the batch size of every call so tests can count
    exactly how many rows each phase scores. generate() never calls forward().
    """

    def __init__(self, vocab_size=32, hidden_size=16, script=None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)
        self.config = type("Config", (), {"is_encoder_decoder": False})()
        self.script = script  # [B*G, completion_len]
        self.forward_rows = []

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        self.forward_rows.append(input_ids.size(0))
        h = self.embed(input_ids)
        pos = torch.arange(1, input_ids.size(1) + 1, device=h.device).view(1, -1, 1)
        h = h.cumsum(1) / pos  # causal context mixing
        if getattr(self, "_adapter_enabled", False):
            h = h + self.adapter(h)
        return type("Out", (), {"logits": self.head(h)})()

    def generate(self, input_ids, attention_mask=None, max_new_tokens=4, **kwargs):
        return torch.cat([input_ids, self.script[:, :max_new_tokens]], dim=1)


class PeftScriptedLM(ScriptedLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = nn.Linear(16, 16)
        self._adapter_enabled = True

    @contextmanager
    def disable_adapter(self):
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = True


class CountingTokenizer:
    eos_token_id = EOS

    def __init__(self):
        self.decode_sizes = []

    def batch_decode(self, token_ids, skip_special_tokens=True):
        self.decode_sizes.append(len(token_ids))
        return [" ".join(str(t) for t in ids.tolist()) for ids in token_ids]


def _fixed_rewards(values):
    def reward_fn(prompts, completions):
        assert len(prompts) == len(completions) == len(values)
        return list(values)
    return reward_fn


def _prompts(B=2, prompt_len=3):
    ids = torch.randint(2, 32, (B, prompt_len))
    mask = torch.ones(B, prompt_len, dtype=torch.long)
    ids[0, 0] = PAD  # left-padded first prompt
    mask[0, 0] = 0
    return {"input_ids": ids, "attention_mask": mask}


LONG = [5, 6, 7, 8]   # no EOS: all 4 completion tokens real
SHORT = [5, EOS, PAD, PAD]  # stops after 2 tokens


def _script(*rows):
    return torch.tensor(rows)


def _setup(method_cls, script, rewards, ref=True, **kwargs):
    torch.manual_seed(0)
    model = ScriptedLM(script=script)
    ref_model = None
    if ref:
        ref_model = ScriptedLM().eval()
    method = method_cls(
        reward_fn=_fixed_rewards(rewards), tokenizer=CountingTokenizer(),
        max_new_tokens=4, **({"ref_model": ref_model} if ref else {}), **kwargs,
    )
    method._pad_token_id = PAD
    return model, ref_model, method


def _avg(model, ids, mask, labels):
    with torch.no_grad():
        logps, loss_mask = forward_per_token_logps(model, ids, mask, labels)
        return masked_avg_logps(logps, loss_mask)


# --------------------------------------------------------------------------- #


class TestGenerateAndScore:
    def test_decodes_unique_prompts_once(self):
        torch.manual_seed(0)
        B, G = 3, 4
        seen = {}

        def reward_fn(prompts, completions):
            seen["prompts"] = prompts
            seen["completions"] = completions
            return [0.0] * len(prompts)

        model = ScriptedLM(script=torch.randint(2, 32, (B * G, 4)))
        tok = CountingTokenizer()
        method = GRPOMethod(reward_fn=reward_fn, tokenizer=tok, num_generations=G, beta=0.0, max_new_tokens=4)
        batch = _prompts(B)
        method._generate_and_score(model, batch)

        assert tok.decode_sizes == [B, B * G]  # B unique prompts, then completions
        expected = tok.batch_decode(batch["input_ids"])
        assert len(seen["prompts"]) == len(seen["completions"]) == B * G
        assert seen["prompts"] == [expected[i // G] for i in range(B * G)]


class _DDPLike(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _CompiledLike(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self._orig_mod = mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class TestReferenceUnwrap:
    @pytest.mark.parametrize("wrap", [
        lambda m: _DDPLike(m),
        lambda m: _CompiledLike(m),
        lambda m: _DDPLike(_CompiledLike(m)),
    ])
    def test_wrapped_peft_model_uses_disable_adapter(self, wrap):
        torch.manual_seed(0)
        peft = PeftScriptedLM()
        wrapped = wrap(peft)
        method = GRPOMethod(reward_fn=_fixed_rewards([]), tokenizer=CountingTokenizer())
        ids = torch.randint(2, 32, (2, 6))
        mask = torch.ones_like(ids)
        labels = ids.clone()
        labels[:, :3] = -100

        assert method._has_reference(wrapped) is True
        ref = method._reference_logps(wrapped, ids, mask, labels)

        with peft.disable_adapter():
            expected = _avg(peft, ids, mask, labels)
        assert ref is not None
        assert torch.allclose(ref, expected)
        assert not torch.allclose(ref, _avg(peft, ids, mask, labels))  # adapter on differs
        assert peft._adapter_enabled  # restored


class TestTrimTrailingPadding:
    def test_strips_right_pad_and_keeps_left_pad(self):
        ids = torch.tensor([[0, 0, 5, 6, 7, 0, 0], [0, 4, 5, 6, 0, 0, 0]])
        mask = torch.tensor([[0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0]])
        labels = torch.full_like(ids, -100)
        t_ids, t_mask, t_labels = _trim_trailing_padding(ids, mask, labels)
        assert t_ids.tolist() == [[0, 0, 5, 6, 7], [0, 4, 5, 6, 0]]
        assert t_mask.tolist() == [[0, 0, 1, 1, 1], [0, 1, 1, 1, 0]]
        assert t_labels.shape == t_ids.shape

    def test_min_len_and_noop(self):
        ids = torch.tensor([[5, 0, 0, 0]])
        mask = torch.tensor([[1, 0, 0, 0]])
        assert _trim_trailing_padding(ids, mask, ids, min_len=3)[0].tolist() == [[5, 0, 0]]
        full = torch.ones(1, 4, dtype=torch.long)
        assert _trim_trailing_padding(full, full, full)[0] is full


# --------------------------------------------------------------------------- #


def _grpo_reference_loss(method, model, exp, ref_full):
    """The unoptimized GRPO loss over every row (masked rows weighted 0)."""
    logps, loss_mask = forward_per_token_logps(model, exp["input_ids"], exp["attention_mask"], exp["labels"])
    avg = masked_avg_logps(logps, loss_mask)
    obj = exp["advantages"] * torch.exp(avg - avg.detach())
    m = exp["advantage_mask"]
    denom = m.sum().clamp(min=1)
    d = ref_full - avg
    kl = ((torch.exp(d) - d - 1) * m).sum() / denom
    return -(obj * m).sum() / denom + method.beta * kl


class TestGRPOSkipsMaskedRows:
    def test_partial_zero_variance_skips_inactive_rows(self):
        # Group 0 tied (inactive, long completions); group 1 informative and short.
        script = _script(LONG, LONG, SHORT, SHORT)
        model, ref_model, method = _setup(
            GRPOMethod, script, [1.0, 1.0, 0.0, 2.0], num_generations=2,
            beta=0.04, dynamic_sampling=True,
        )
        exp = method.rollout(model, _prompts(2))

        assert ref_model.forward_rows == [2]  # only the informative group
        assert exp["input_ids"].shape == (4, 7)
        assert exp["advantage_mask"].tolist() == [0.0, 0.0, 1.0, 1.0]
        assert exp["ref_logps"].shape == (4,)
        assert exp["ref_logps"][:2].tolist() == [0.0, 0.0]
        ref_full = _avg(ref_model, exp["input_ids"], exp["attention_mask"], exp["labels"])
        assert torch.allclose(exp["ref_logps"][2:], ref_full[2:], atol=1e-6)

        model.forward_rows.clear()
        loss, metrics = method(model, exp, training=True)
        assert model.forward_rows == [2]
        expected = _grpo_reference_loss(method, model, exp, ref_full)
        assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
        assert loss.requires_grad
        assert metrics["ratio_mean"] == pytest.approx(1.0)

    def test_all_zero_variance_skips_ref_and_minimizes_policy(self):
        script = _script(LONG, SHORT, LONG, SHORT)
        model, ref_model, method = _setup(
            GRPOMethod, script, [1.0] * 4, num_generations=2,
            beta=0.04, dynamic_sampling=True,
        )
        exp = method.rollout(model, _prompts(2))

        assert ref_model.forward_rows == []
        assert exp["ref_logps"].tolist() == [0.0] * 4
        assert exp["rollout_metrics"]["zero_variance_groups"] == 1.0

        model.forward_rows.clear()
        loss, metrics = method(model, exp, training=True)
        assert model.forward_rows == [1]
        assert loss.item() == 0.0
        assert loss.requires_grad
        loss.backward()
        assert (metrics["kl"], metrics["policy_loss"], metrics["ratio_mean"]) == (0.0, 0.0, 1.0)

    def test_all_zero_variance_without_reference_keeps_none(self):
        script = _script(LONG, LONG)
        model, _, method = _setup(
            GRPOMethod, script, [1.0, 1.0], ref=False, num_generations=2,
            beta=0.04, dynamic_sampling=True,
        )
        exp = method.rollout(model, _prompts(1))
        assert exp["ref_logps"] is None
        assert method._warned_no_ref


# --------------------------------------------------------------------------- #


def _dpo_reference_loss(method, model, ref_model, exp, active_pairs):
    B = exp["input_ids"].size(0) // 2
    pol = forward_per_token_logps(model, exp["input_ids"], exp["attention_mask"], exp["labels"])
    pol = masked_avg_logps(*pol)
    ref = _avg(ref_model, exp["input_ids"], exp["attention_mask"], exp["labels"])
    x = method.beta * ((pol[:B] - pol[B:]) - (ref[:B] - ref[B:]))
    per_pair = -F.logsigmoid(x)
    return per_pair[active_pairs].mean(), ref


class TestOnlineDPOSkipsTiedPairs:
    def test_partial_ties_forward_only_active_pairs(self):
        # Pair 0 tied (long rows), pair 1 informative (short rows).
        script = _script(LONG, LONG, SHORT, SHORT)
        model, ref_model, method = _setup(
            OnlineDPOMethod, script, [1.0, 1.0, 0.0, 2.0], num_generations=2, beta=0.1,
        )
        exp = method.rollout(model, _prompts(2))

        assert ref_model.forward_rows == [2]
        assert exp["input_ids"].shape == (4, 7)
        assert exp["ref_chosen_logps"].shape == exp["ref_rejected_logps"].shape == (2,)
        assert exp["pair_mask"].tolist() == [0.0, 1.0]
        assert exp["ref_chosen_logps"][0].item() == 0.0
        assert exp["ref_rejected_logps"][0].item() == 0.0

        model.forward_rows.clear()
        loss, metrics = method(model, exp, training=True)
        assert model.forward_rows == [2]
        model.forward_rows.clear()
        expected, ref = _dpo_reference_loss(method, model, ref_model, exp, [1])
        assert torch.allclose(exp["ref_chosen_logps"][1], ref[1], atol=1e-6)
        assert torch.allclose(exp["ref_rejected_logps"][1], ref[3], atol=1e-6)
        assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
        assert loss.requires_grad
        assert metrics["tied_pairs"] == pytest.approx(0.5)

    def test_all_tied_skips_ref_and_minimizes_policy(self):
        script = _script(LONG, SHORT, LONG, SHORT)
        model, ref_model, method = _setup(
            OnlineDPOMethod, script, [1.0] * 4, num_generations=2,
        )
        exp = method.rollout(model, _prompts(2))

        assert ref_model.forward_rows == []
        assert exp["ref_chosen_logps"].tolist() == [0.0, 0.0]
        assert exp["ref_rejected_logps"].tolist() == [0.0, 0.0]
        assert exp["input_ids"].size(0) == 4

        model.forward_rows.clear()
        loss, metrics = method(model, exp, training=True)
        assert model.forward_rows == [2]
        assert loss.item() == 0.0
        assert loss.requires_grad
        loss.backward()
        assert metrics["implicit_reward_margin"] == 0.0

    def test_all_tied_still_requires_reference(self):
        script = _script(LONG, LONG)
        model, _, method = _setup(
            OnlineDPOMethod, script, [1.0, 1.0], ref=False, num_generations=2,
        )
        with pytest.raises(ValueError, match="reference policy"):
            method.rollout(model, _prompts(1))


# --------------------------------------------------------------------------- #


class TestRAFTSkipsFilteredWinners:
    def test_partial_filter_forwards_only_kept_winners(self):
        # Winners: row 1 (reward 1, filtered, long) and row 3 (reward 2, kept, short).
        script = _script(SHORT, LONG, SHORT, SHORT)
        model, _, method = _setup(
            RAFTMethod, script, [0.0, 1.0, 0.0, 2.0], ref=False,
            num_generations=2, min_reward=1.5,
        )
        exp = method.rollout(model, _prompts(2))
        assert exp["keep_mask"].tolist() == [0.0, 1.0]
        assert exp["input_ids"].shape == (2, 7)

        model.forward_rows.clear()
        loss, _ = method(model, exp, training=True)
        assert model.forward_rows == [1]

        logps, mask = forward_per_token_logps(
            model, exp["input_ids"][1:], exp["attention_mask"][1:], exp["labels"][1:],
        )
        expected = -(logps * mask).sum() / mask.sum()
        assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
        assert loss.requires_grad

    def test_all_filtered_minimal_forward(self):
        script = _script(LONG, SHORT, SHORT, LONG)
        model, _, method = _setup(
            RAFTMethod, script, [0.0, 1.0, 0.0, 2.0], ref=False,
            num_generations=2, min_reward=100.0,
        )
        exp = method.rollout(model, _prompts(2))

        model.forward_rows.clear()
        loss, _ = method(model, exp, training=True)
        assert model.forward_rows == [1]
        assert loss.item() == 0.0
        assert loss.requires_grad
        loss.backward()

    def test_winner_trailing_padding_trimmed(self):
        # Long completions lose; both winners stop after 2 tokens.
        script = _script(LONG, SHORT, SHORT, LONG)
        model, _, method = _setup(
            RAFTMethod, script, [0.0, 1.0, 1.0, 0.0], ref=False, num_generations=2,
        )
        exp = method.rollout(model, _prompts(2, prompt_len=3))

        assert exp["input_ids"].shape == (2, 3 + 2)
        assert exp["input_ids"][:, 3:].tolist() == [[5, EOS], [5, EOS]]
        assert exp["rollout_metrics"]["completion_length"] == 2.0
        assert exp["input_ids"][0, 0].item() == PAD  # left pad preserved


# --------------------------------------------------------------------------- #


class _TinyTrainLM(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)
        self.config = type("Config", (), {"is_encoder_decoder": False, "use_return_dict": True})()

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        return type("Out", (), {"logits": self.head(self.embed(input_ids)), "loss": None})()

    def get_input_embeddings(self):
        return self.embed

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        pass

    def enable_input_require_grads(self):
        pass

    def save_pretrained(self, path, is_main_process=True, save_function=None, **kwargs):
        if is_main_process:
            os.makedirs(path, exist_ok=True)
            (save_function or torch.save)(self.state_dict(), os.path.join(path, "model.pt"))


class _FakeTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "</s>"
    eos_token_id = 1

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


class TestGroupByLengthTraining:
    def test_short_training_run(self):
        from datasets import Dataset
        torch.manual_seed(0)
        lengths = [4 + (i * 5) % 13 for i in range(24)]
        ds = Dataset.from_dict({
            "input_ids": [torch.randint(2, 64, (n,)).tolist() for n in lengths],
            "attention_mask": [[1] * n for n in lengths],
            "labels": [[-100] * 2 + torch.randint(2, 64, (n - 2,)).tolist() for n in lengths],
        })
        tmpdir = tempfile.mkdtemp()
        try:
            config = TrainingConfig(
                output_dir=tmpdir, num_epochs=1, batch_size=4, learning_rate=1e-3,
                mixed_precision="no", gradient_checkpointing=False,
                save_on_epoch_end=False, logging_steps=1, group_by_length=True,
            )
            trainer = GrimoireTrainer(
                model=_TinyTrainLM(), tokenizer=_FakeTokenizer(), config=config,
                loss_fn=SFTLoss(), train_dataset=ds,
            )
            dl = trainer.train_dataloader
            sampler = getattr(getattr(dl, "batch_sampler", None), "sampler", None) or dl.sampler
            assert isinstance(sampler, LengthGroupedSampler)
            trainer.train()
            assert trainer.global_step == 6
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
