"""Unit tests for FSDP lifecycle fixes, freeze_modules, and Adafactor config."""

import copy
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from accelerate.utils import DistributedType
from datasets import Dataset

from grimoire import GrimoireTrainer, TrainingConfig
from grimoire.losses.sft import SFTLoss
from grimoire.trainer import Adafactor


class TinyLM(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=16):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.vision_tower = nn.Linear(hidden_size, hidden_size)
        self.layer0 = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.vocab_size = vocab_size
        self.config = type("Config", (), {"is_encoder_decoder": False, "use_return_dict": True})()

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        h = self.embed_tokens(input_ids)
        h = torch.relu(self.layer0(h))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[..., :-1, :].contiguous().view(-1, self.vocab_size),
                labels[..., 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return type("Output", (), {"logits": logits, "loss": loss})()

    def get_input_embeddings(self):
        return self.embed_tokens

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        pass

    def enable_input_require_grads(self):
        pass

    def save_pretrained(self, output_dir, **kwargs):
        pass


class DummyTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1

    def __len__(self):
        return 64

    def save_pretrained(self, output_dir):
        pass


def _make_sft_dataset(n=8, seq_len=8, vocab=64):
    rows = []
    for i in range(n):
        ids = [(i + j) % (vocab - 2) + 2 for j in range(seq_len)]
        labels = [-100, -100] + ids[2:]
        rows.append({"input_ids": ids, "attention_mask": [1] * seq_len, "labels": labels})
    return Dataset.from_list(rows)


class TestFreezeModules:
    def test_substring_and_glob_matching(self):
        model = TinyLM()
        frozen, trainable, total = GrimoireTrainer._apply_freeze_modules(
            model, ["vision_tower", "embed_*", "lm_head"]
        )
        assert frozen + trainable == total
        assert not model.embed_tokens.weight.requires_grad
        assert not model.vision_tower.weight.requires_grad
        assert not model.vision_tower.bias.requires_grad
        assert not model.lm_head.weight.requires_grad
        assert model.layer0.weight.requires_grad
        assert model.layer0.bias.requires_grad

    def test_all_frozen_raises_value_error(self, tmp_path):
        model = TinyLM()
        cfg = TrainingConfig(
            output_dir=str(tmp_path),
            num_epochs=1,
            batch_size=2,
            mixed_precision="no",
            gradient_checkpointing=False,
            freeze_modules=["*"],
        )
        with pytest.raises(ValueError, match="No trainable parameters"):
            GrimoireTrainer(
                model=model,
                tokenizer=DummyTokenizer(),
                config=cfg,
                loss_fn=SFTLoss(),
                train_dataset=_make_sft_dataset(),
            )

    def test_frozen_weights_stay_bit_identical_during_sft_adafactor(self, tmp_path):
        model = TinyLM()
        emb_before = copy.deepcopy(model.embed_tokens.weight.detach())
        head_before = copy.deepcopy(model.lm_head.weight.detach())
        layer_before = copy.deepcopy(model.layer0.weight.detach())

        cfg = TrainingConfig(
            output_dir=str(tmp_path),
            num_epochs=1,
            batch_size=2,
            learning_rate=1e-2,
            mixed_precision="no",
            gradient_checkpointing=False,
            optimizer="adafactor",
            adafactor_decay_rate=-0.75,
            adafactor_clip_threshold=1.5,
            freeze_modules=["embed_tokens", "vision_tower", "lm_head"],
            save_on_epoch_end=False,
            logging_steps=1,
        )
        trainer = GrimoireTrainer(
            model=model,
            tokenizer=DummyTokenizer(),
            config=cfg,
            loss_fn=SFTLoss(),
            train_dataset=_make_sft_dataset(n=8),
        )
        assert isinstance(trainer.optimizer.optimizer, Adafactor)
        assert trainer.optimizer.optimizer.defaults["decay_rate"] == -0.75
        assert trainer.optimizer.optimizer.defaults["clip_threshold"] == 1.5

        trainer.train()

        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        assert torch.equal(unwrapped.embed_tokens.weight.detach().cpu(), emb_before)
        assert torch.equal(unwrapped.lm_head.weight.detach().cpu(), head_before)
        assert not torch.equal(unwrapped.layer0.weight.detach().cpu(), layer_before)


class TestAdafactorAndOptimizerSafety:
    def test_adafactor_skips_empty_fsdp_shards(self):
        empty = nn.Parameter(torch.empty(0, dtype=torch.float32))
        empty.grad = torch.empty(0, dtype=torch.float32)
        non_empty = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
        non_empty.grad = torch.full((4, 4), 0.5, dtype=torch.float32)

        opt = Adafactor([empty, non_empty], lr=1e-2, scale_parameter=True)
        opt.step()

        assert empty.numel() == 0
        assert torch.isfinite(non_empty).all()
        assert (non_empty < 1.0).all()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("shape", [(8, 6), (2, 4, 6), (8,)], ids=["2d", "3d_moe", "1d"])
    def test_adafactor_zero_rows_cols_and_all_zero_grads_stay_finite(self, dtype, shape):
        """Zero rows/cols and all-zero first-step grads (e.g. unrouted MoE experts)
        must never produce NaN/Inf in fp32 or bf16."""
        torch.manual_seed(0)
        p_partial = nn.Parameter(torch.randn(shape, dtype=dtype))
        p_zero = nn.Parameter(torch.randn(shape, dtype=dtype))
        p_zero_init = p_zero.detach().clone()

        opt = Adafactor([p_partial, p_zero], lr=1e-2, scale_parameter=True, weight_decay=0.0)

        for step in range(3):
            g = torch.randn(shape, dtype=dtype)
            if len(shape) >= 2:
                g[..., 0, :] = 0.0  # zero row
                g[..., :, 0] = 0.0  # zero col
            else:
                g[0] = 0.0
            p_partial.grad = g
            # All-zero gradient from step 1 (simulates unrouted MoE expert)
            p_zero.grad = torch.zeros(shape, dtype=dtype)
            opt.step()

            assert torch.isfinite(p_partial).all(), f"Non-finite p_partial at step {step}"
            assert torch.isfinite(p_zero).all(), f"Non-finite p_zero at step {step}"

        # Unrouted expert stays unchanged when weight_decay=0
        assert torch.equal(p_zero.detach(), p_zero_init)
        # Optimizer state is kept in float32 even for bf16 parameters
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    assert v.dtype == torch.float32

    def test_create_optimizer_skips_empty_groups_and_cpu_fused(self, tmp_path):
        # Model with no bias/norm params -> no_decay group is empty
        class BiasFreeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Linear(8, 8, bias=False)

        trainer = object.__new__(GrimoireTrainer)
        trainer.config = TrainingConfig(output_dir=str(tmp_path), optimizer="adamw", learning_rate=1e-3)
        opt = trainer._create_optimizer(BiasFreeModel())
        assert len(opt.param_groups) == 1
        assert not opt.defaults.get("fused")


class TestFSDPLifecycle:
    def test_validate_token_ids_uses_num_embeddings_for_sharded_weights(self):
        class ShardedEmb(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_embeddings = 64
                # Simulate FSDP 1D flat sharded tensor smaller than vocab_size
                self.weight = nn.Parameter(torch.zeros(16))

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = ShardedEmb()

            def get_input_embeddings(self):
                return self.emb

        trainer = object.__new__(GrimoireTrainer)
        trainer.model = FakeModel()
        trainer.accelerator = MagicMock()
        trainer.accelerator.unwrap_model.side_effect = lambda m: m
        trainer.train_dataloader = MagicMock()
        trainer.train_dataloader.dataset = [{"input_ids": [0, 32, 63]}]

        # Must pass because num_embeddings=64 even though weight.shape[0]==16
        trainer._validate_token_ids()

        # Out-of-bounds token (>= 64) still caught
        trainer.train_dataloader.dataset = [{"input_ids": [0, 64]}]
        with pytest.raises(ValueError, match="exceeds model embedding table size"):
            trainer._validate_token_ids()

    def test_fsdp_prepares_model_before_creating_optimizer(self, tmp_path):
        call_order = []

        class FakeAccelerator:
            distributed_type = DistributedType.FSDP
            is_main_process = True
            num_processes = 2
            device = torch.device("cpu")

            def __init__(self, **kwargs):
                pass

            def prepare(self, *args):
                if len(args) == 1:
                    call_order.append(("prepare_model", type(args[0]).__name__))
                    return args[0]
                call_order.append(("prepare_rest", len(args)))
                return args

            def unwrap_model(self, m):
                return m

        orig_create_opt = GrimoireTrainer._create_optimizer

        def tracked_create_opt(self, model):
            call_order.append(("create_optimizer", type(model).__name__))
            return orig_create_opt(self, model)

        model = TinyLM()
        cfg = TrainingConfig(
            output_dir=str(tmp_path),
            num_epochs=1,
            batch_size=2,
            mixed_precision="no",
            gradient_checkpointing=False,
            optimizer="adamw",
            save_on_epoch_end=False,
        )
        with patch("grimoire.trainer.Accelerator", FakeAccelerator), patch.object(
            GrimoireTrainer, "_create_optimizer", tracked_create_opt
        ):
            GrimoireTrainer(
                model=model,
                tokenizer=DummyTokenizer(),
                config=cfg,
                loss_fn=SFTLoss(),
                train_dataset=_make_sft_dataset(),
            )

        assert call_order == [
            ("prepare_model", "TinyLM"),
            ("create_optimizer", "TinyLM"),
            ("prepare_rest", 3),
        ]

    @pytest.mark.parametrize("is_main", [True, False])
    def test_fsdp_save_model_gathers_state_dict_on_all_ranks(self, tmp_path, is_main):
        trainer = object.__new__(GrimoireTrainer)
        trainer.config = TrainingConfig(output_dir=str(tmp_path))
        unwrapped = MagicMock()
        trainer.model = MagicMock()
        trainer.tokenizer = MagicMock()
        trainer.accelerator = MagicMock()
        trainer.accelerator.distributed_type = DistributedType.FSDP
        trainer.accelerator.is_main_process = is_main
        trainer.accelerator.unwrap_model.return_value = unwrapped
        fake_sd = {"w": torch.zeros(2)} if is_main else {}
        trainer.accelerator.get_state_dict.return_value = fake_sd

        out = str(tmp_path / "saved")
        trainer.save_model(out)

        # All ranks participate in barriers and collective get_state_dict
        assert trainer.accelerator.wait_for_everyone.call_count == 2
        trainer.accelerator.get_state_dict.assert_called_once_with(trainer.model)

        if is_main:
            unwrapped.save_pretrained.assert_called_once_with(
                out,
                is_main_process=True,
                save_function=trainer.accelerator.save,
                state_dict=fake_sd,
            )
            trainer.tokenizer.save_pretrained.assert_called_once_with(out)
        else:
            unwrapped.save_pretrained.assert_not_called()
            trainer.tokenizer.save_pretrained.assert_not_called()

    def test_fsdp_save_model_restores_initial_param_dtypes(self, tmp_path):
        trainer = object.__new__(GrimoireTrainer)
        trainer.config = TrainingConfig(output_dir=str(tmp_path))
        trainer._initial_param_dtypes = {
            "layer.weight": torch.bfloat16,
            "half.weight": torch.float16,
            "norm.weight": torch.float32,
        }
        unwrapped = MagicMock()
        trainer.model = MagicMock()
        trainer.tokenizer = MagicMock()
        trainer.accelerator = MagicMock()
        trainer.accelerator.distributed_type = DistributedType.FSDP
        trainer.accelerator.is_main_process = True
        trainer.accelerator.unwrap_model.return_value = unwrapped
        # Simulate FSDP mixed_precision upcasting trainable params to float32
        gathered = {
            "layer.weight": torch.ones(4, dtype=torch.float32),
            "half.weight": torch.ones(4, dtype=torch.float32),
            "norm.weight": torch.ones(4, dtype=torch.float32),
            "rotary.inv_freq": torch.ones(4, dtype=torch.float32),  # fp32 buffer
            "step_count": torch.tensor([3], dtype=torch.int64),
        }
        trainer.accelerator.get_state_dict.return_value = gathered

        out = str(tmp_path / "saved_bf16")
        trainer.save_model(out)

        saved_sd = unwrapped.save_pretrained.call_args.kwargs["state_dict"]
        assert saved_sd["layer.weight"].dtype == torch.bfloat16
        assert saved_sd["half.weight"].dtype == torch.float16
        assert saved_sd["norm.weight"].dtype == torch.float32
        assert saved_sd["rotary.inv_freq"].dtype == torch.float32
        assert saved_sd["step_count"].dtype == torch.int64

