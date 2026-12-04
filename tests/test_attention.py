"""Chunked eager attention (grimoire/attention.py): against reference eager math on CPU/CUDA,
and against DeepSeek-V4's own eager path when transformers ships it."""
from types import SimpleNamespace

import pytest
import torch

import grimoire.attention as ga

try:
    import transformers
except ImportError:
    transformers = None

needs_transformers = pytest.mark.skipif(transformers is None, reason="transformers not installed")
needs_dsv4 = pytest.mark.skipif(transformers is None or not hasattr(transformers, "DeepseekV4Config"),
                                reason="transformers without deepseek_v4 (5.20+)")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))]


def reference_attention(query, key, value, mask, sinks, scaling):
    """Textbook eager attention with repeated KV heads and sink logits; output (B, S, H, D)."""
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
    logits = torch.matmul(query, key.transpose(2, 3)) * scaling
    if mask is not None:
        logits = logits + mask
    if sinks is not None:
        logits = torch.cat([logits, sinks.reshape(1, -1, 1, 1).expand(*logits.shape[:-1], 1)], dim=-1)
    logits = logits - logits.max(dim=-1, keepdim=True).values
    probs = torch.softmax(logits, dim=-1)
    if sinks is not None:
        probs = probs[..., :-1]
    return torch.matmul(probs, value).transpose(1, 2)


def attention_inputs(device, b=2, h=4, hkv=2, s=40, k=48, d=8, mask=True, sinks=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=g).to(device).requires_grad_(True)  # noqa: E731
    query, key, value = rand(b, h, s, d), rand(b, hkv, k, d), rand(b, hkv, k, d)
    m = None
    if mask:                    # causal over the last s keys (k - s cached prefix); never a fully masked row
        allowed = torch.arange(k)[None, :] <= torch.arange(s)[:, None] + (k - s)
        m = torch.zeros(b, 1, s, k).masked_fill(~allowed, float("-inf")).to(device)
    return query, key, value, m, rand(h) if sinks else None


def grads_of(out, tensors):
    out.pow(2).sum().backward()
    grads = [t.grad.clone() for t in tensors]
    for t in tensors:
        t.grad = None
    return grads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("sinks", [False, True])
def test_attention_block_matches_reference(device, mask, sinks):
    query, key, value, m, sk = attention_inputs(device, mask=mask, sinks=sinks)
    leaves = [t for t in (query, key, value, sk) if t is not None]
    scaling = query.shape[-1] ** -0.5

    ours = ga._attention_block(query, key, value, m, sk, scaling)          # (B, H, S, D)
    ref = reference_attention(query, key, value, m, sk, scaling)            # (B, S, H, D)
    torch.testing.assert_close(ours.transpose(1, 2), ref, atol=1e-5, rtol=1e-5)
    for a, r in zip(grads_of(ours.transpose(1, 2), leaves), grads_of(ref, leaves)):
        torch.testing.assert_close(a, r, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("sinks_via", ["module", "s_aux"])
def test_chunked_eager_attention_matches_reference(monkeypatch, device, mask, sinks, sinks_via):
    query, key, value, m, sk = attention_inputs(device, mask=mask, sinks=sinks)
    leaves = [t for t in (query, key, value, sk) if t is not None]
    scaling = query.shape[-1] ** -0.5
    b, h, s, _ = query.shape
    monkeypatch.setattr(ga, "_LOGIT_BUDGET", b * h * key.shape[2] * 16)    # 16-query blocks: 3 per row
    blocks = []
    block_fn = ga._attention_block
    monkeypatch.setattr(ga, "_attention_block", lambda *a: (blocks.append(a[0].shape[2]), block_fn(*a))[1])
    module = SimpleNamespace(training=True, sinks=sk if sinks_via == "module" else None)
    s_aux = sk if sinks_via == "s_aux" else None

    out, weights = ga.chunked_eager_attention(module, query, key, value, m, scaling, s_aux=s_aux)
    assert weights is None and out.shape == (b, s, h, query.shape[-1]) and out.is_contiguous()
    ref = reference_attention(query, key, value, m, sk, scaling)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert blocks == [16, 16, 8]
    grads = grads_of(out, leaves)
    assert len(blocks) == 6                   # checkpointed: each block recomputed once in backward
    for a, r in zip(grads, grads_of(ref, leaves)):
        torch.testing.assert_close(a, r, atol=1e-5, rtol=1e-4)

    with torch.no_grad():                     # no checkpointing, broadcast (B, 1, 1, K) padding mask
        pad = None if m is None else torch.zeros_like(m[:, :, :1]).index_fill(-1, torch.arange(3, device=device),
                                                                                float("-inf"))
        out, _ = ga.chunked_eager_attention(module, query, key, value, pad, scaling, s_aux=s_aux)
        torch.testing.assert_close(out, reference_attention(query, key, value, pad, sk, scaling),
                                   atol=1e-5, rtol=1e-5)


def test_chunked_eager_attention_rejects_training_dropout():
    query, key, value, _, _ = attention_inputs("cpu", mask=False, sinks=False)
    with pytest.raises(ValueError, match="dropout"):
        ga.chunked_eager_attention(SimpleNamespace(training=True), query, key, value, None, 1.0, dropout=0.1)


def tiny_dsv4():
    cfg = transformers.DeepseekV4Config(
        vocab_size=128, hidden_size=64, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
        num_hidden_layers=4, num_attention_heads=8, head_dim=32, qk_rope_head_dim=8, q_lora_rank=32,
        o_lora_rank=16, sliding_window=16, index_head_dim=16, index_n_heads=4, index_topk=8, num_hash_layers=0,
        o_groups=2, compress_ratios=[0, 4, 128, 4, 0])      # sliding, CSA, HCA, CSA
    model = transformers.AutoModelForCausalLM.from_config(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "sinks" in n:
                p.normal_()
    return model


@needs_dsv4
def test_chunked_matches_eager_logits_and_grads(monkeypatch):
    torch.manual_seed(0)
    model = tiny_dsv4()
    ids = torch.randint(0, 128, (1, 300))

    def run():
        model.zero_grad()
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        return out.logits.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    logits0, grads0 = run()
    monkeypatch.setattr(ga, "_LOGIT_BUDGET", 8 * 400 * 7)     # ~7 queries per block
    blocks = []
    block_fn = ga._attention_block
    monkeypatch.setattr(ga, "_attention_block", lambda *a: (blocks.append(a[0].shape[2]), block_fn(*a))[1])
    assert ga.enable_chunked_attention(model)
    assert model.config._attn_implementation == ga.ATTN_IMPLEMENTATION
    logits1, grads1 = run()

    assert len(blocks) > 40
    assert torch.allclose(logits0, logits1, atol=1e-5)
    assert grads0.keys() == grads1.keys()
    for n in grads0:
        assert torch.allclose(grads0[n], grads1[n], atol=1e-5, rtol=1e-4), n


@needs_transformers
def test_other_models_untouched():
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=4, num_key_value_heads=2)
    model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    assert not ga.enable_chunked_attention(model)
    assert model.config._attn_implementation == "eager"
