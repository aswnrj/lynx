"""Synthetic-tensor tests for the DeepSeek-V4 sqrtsoftplus routing path.

CPU-only: these exercise ``custom_routing_function_sqrtsoftplus`` directly
with random tensors. No GPU, no Triton, no model load. They validate the
contracts that matter for correctness:

* do-nothing / no-state / prefill == the model's own sqrtsoftplus top-k
* the top-k count is preserved (every token keeps exactly `topk` experts)
* the pruned path consolidates onto fewer unique experts than baseline
* the score-correction bias is threaded into selection
"""

import types

import pytest
import torch

from lynx.routing import (
    _sqrtsoftplus_baseline_topk,
    custom_routing_function_sqrtsoftplus,
)
from lynx.state import LynxState


def _make_state(policy, *, alpha=1.0, beta=2.0, num_experts=64, topk=4,
                profiled=True, prefill=False):
    """Create a LynxState singleton from a synthetic hf_config."""
    LynxState.reset()
    hf_config = types.SimpleNamespace(
        policy=policy,
        alpha=alpha,
        beta=beta,
        num_local_experts=num_experts,
        num_experts_per_tok=topk,
    )
    state = LynxState.create_instance(hf_config)
    state.profile_complete = profiled
    state.is_prefill = prefill
    return state


@pytest.fixture(autouse=True)
def _reset_state():
    yield
    LynxState.reset()


def _unique_count(topk_ids):
    return int(torch.unique(topk_ids).numel())


def test_none_state_matches_baseline():
    LynxState.reset()
    torch.manual_seed(0)
    gating = torch.randn(16, 64)
    w, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=4, renormalize=True
    )
    bw, bids = _sqrtsoftplus_baseline_topk(gating, 4, True, None, 1.0)
    assert torch.equal(ids, bids)
    assert torch.allclose(w, bw)


def test_do_nothing_matches_baseline():
    _make_state("do-nothing")
    torch.manual_seed(1)
    gating = torch.randn(16, 64)
    w, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=4, renormalize=True
    )
    bw, bids = _sqrtsoftplus_baseline_topk(gating, 4, True, None, 1.0)
    assert torch.equal(ids, bids)
    assert torch.allclose(w, bw)


def test_prefill_is_noop():
    _make_state("quant_alpha1_beta1_optimized", profiled=True, prefill=True)
    torch.manual_seed(2)
    gating = torch.randn(16, 64)
    w, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=4, renormalize=True
    )
    bw, bids = _sqrtsoftplus_baseline_topk(gating, 4, True, None, 1.0)
    assert torch.equal(ids, bids)
    assert torch.allclose(w, bw)


def test_topk_count_preserved():
    topk = 6
    _make_state("quant_alpha1_beta1_optimized", num_experts=128, topk=topk)
    torch.manual_seed(3)
    gating = torch.randn(48, 128)
    w, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=topk, renormalize=True
    )
    assert ids.shape == (48, topk)
    assert w.shape == (48, topk)
    # every selected id is a valid expert
    assert int(ids.min()) >= 0 and int(ids.max()) < 128
    # exactly topk distinct experts per token (no expert collapsed twice)
    for row in ids:
        assert torch.unique(row).numel() == topk
    assert torch.isfinite(w).all()


def test_fewer_unique_experts_than_baseline():
    topk = 4
    num_experts = 64
    _make_state("quant_alpha1_beta1_optimized",
                num_experts=num_experts, topk=topk)
    torch.manual_seed(4)
    # Structured logits: a global popularity component shared across the
    # batch so consolidation is deterministic, plus per-token noise.
    popularity = torch.randn(num_experts) * 2.0
    gating = torch.randn(32, num_experts) * 0.5 + popularity.unsqueeze(0)

    _, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=topk, renormalize=True
    )
    _, bids = _sqrtsoftplus_baseline_topk(gating, topk, True, None, 1.0)

    assert _unique_count(ids) < _unique_count(bids)


def test_bias_threaded_selection():
    _make_state("do-nothing", num_experts=64, topk=4)
    torch.manual_seed(5)
    gating = torch.randn(16, 64)
    bias = torch.randn(64)

    w, ids = custom_routing_function_sqrtsoftplus(
        gating, gating, topk=4, renormalize=True,
        e_score_correction_bias=bias,
    )
    bw, bids = _sqrtsoftplus_baseline_topk(gating, 4, True, bias, 1.0)
    assert torch.equal(ids, bids)
    assert torch.allclose(w, bw)

    # bias must actually influence selection (differs from unbiased)
    _, ids_nobias = _sqrtsoftplus_baseline_topk(gating, 4, True, None, 1.0)
    assert not torch.equal(ids, ids_nobias)
