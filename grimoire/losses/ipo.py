import torch

from ..data.preference import PreferenceCollator
from .dpo import _find_adapter_model
from .utils import (
    DEFAULT_FUSED_CHUNK_SIZE,
    _disable_grad_checkpointing,
    concatenate_preference,
    forward_per_token_logps,
    masked_avg_logps,
)


class IPOLoss:
    """IPO (Identity Preference Optimization) loss.

    Paper: "A General Theoretical Paradigm to Understand Learning from Human Feedback"
           arXiv:2310.12036 (Azar et al., DeepMind)

    Loss = mean((log(pi/pi_ref)(chosen) - log(pi/pi_ref)(rejected) - 1/(2*beta))^2)

    Replaces DPO's log-sigmoid with a squared loss to prevent overfitting
    on noisy preference data. The 1/(2*beta) term acts as a target margin.
    Requires a frozen reference model like DPO.
    """

    def __init__(self, ref_model=None, beta=0.1, label_pad_token_id=-100, fused=True,
                 fused_chunk_size=DEFAULT_FUSED_CHUNK_SIZE):
        if ref_model is not None and ref_model.training:
            raise ValueError("ref_model must be in eval mode (call ref_model.eval() first)")
        self.ref_model = ref_model
        self.beta = beta
        self.label_pad_token_id = label_pad_token_id
        self.fused = fused
        self.fused_chunk_size = fused_chunk_size
        self._pad_token_id = 0

    def __call__(self, model, batch, training=True):
        if not training:
            return self._eval_forward(model, batch)
        return self._train_forward(model, batch)

    def create_collator(self, pad_token_id):
        self._pad_token_id = pad_token_id
        return PreferenceCollator(pad_token_id=pad_token_id, label_pad_token_id=self.label_pad_token_id)

    def _avg_logps(self, model, input_ids, attention_mask, labels):
        per_token_logps, loss_mask = forward_per_token_logps(
            model, input_ids, attention_mask, labels, self.label_pad_token_id,
            fused=self.fused, fused_chunk_size=self.fused_chunk_size,
        )
        return masked_avg_logps(per_token_logps, loss_mask)

    def _train_forward(self, model, batch):
        len_chosen = batch["chosen_input_ids"].size(0)

        # Concatenate chosen + rejected for a single forward pass
        input_ids, attention_mask, labels = self._concatenate(batch)

        # Reference log-probs: cached values, or a no-grad forward.  The
        # frozen pass runs BEFORE the policy forward so its activations never
        # coexist with the policy's autograd graph — lower peak memory.
        if "ref_chosen_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"].to(input_ids.device)
            ref_rejected_logps = batch["ref_rejected_logps"].to(input_ids.device)
        else:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_logps = self._avg_logps(self.ref_model, input_ids, attention_mask, labels)
                elif (peft_model := _find_adapter_model(model)) is not None:
                    with _disable_grad_checkpointing(peft_model), peft_model.disable_adapter():
                        ref_logps = self._avg_logps(model, input_ids, attention_mask, labels)
                else:
                    raise ValueError("IPOLoss requires either a ref_model, cached ref log probs in the batch, or a PEFT model with disable_adapter()")
            ref_chosen_logps = ref_logps[:len_chosen]
            ref_rejected_logps = ref_logps[len_chosen:]

        # Policy log-probs
        all_logps = self._avg_logps(model, input_ids, attention_mask, labels)
        del input_ids, attention_mask, labels  # Free concatenated tensors
        chosen_logps = all_logps[:len_chosen]
        rejected_logps = all_logps[len_chosen:]

        # IPO loss: ((log_ratio_chosen - log_ratio_rejected) - 1/(2*beta))^2
        pi_logratios = chosen_logps - rejected_logps
        ref_logratios = ref_chosen_logps - ref_rejected_logps
        logits_diff = pi_logratios - ref_logratios
        loss = ((logits_diff - 1.0 / (2.0 * self.beta)) ** 2).mean()

        # Implicit rewards: beta * (log pi(y|x) - log pi_ref(y|x))
        chosen_rewards = self.beta * (chosen_logps - ref_chosen_logps).detach()
        rejected_rewards = self.beta * (rejected_logps - ref_rejected_logps).detach()

        # One GPU->CPU sync for all metrics instead of one per .item()
        metric_keys = ("chosen_rewards", "rejected_rewards", "reward_margin", "reward_accuracy", "log_odds_ratio")
        metric_vals = torch.stack([
            chosen_rewards.mean(),
            rejected_rewards.mean(),
            (chosen_rewards - rejected_rewards).mean(),
            (chosen_rewards > rejected_rewards).float().mean(),
            logits_diff.detach().mean(),
        ]).tolist()
        metrics = dict(zip(metric_keys, metric_vals))

        return loss, metrics

    def _eval_forward(self, model, batch):
        """Eval uses the same forward pass as training."""
        return self._train_forward(model, batch)

    def _concatenate(self, batch):
        """Concatenate chosen and rejected into a single batch, padding to equal length."""
        return concatenate_preference(batch, self._pad_token_id, self.label_pad_token_id)
