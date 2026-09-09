import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.ray_trainer import (
    mark_rescued_group_masks,
    neutralize_rescue_forced_log_probs,
    select_rescue_replacement,
    validate_rescue_rollout_correction_mode,
)
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_rejection_mask


def test_seeded_replacement_is_deterministic_and_covers_group():
    idxs = list(range(8))
    first = select_rescue_replacement(idxs, seed=42, step=17, group_ordinal=3)
    second = select_rescue_replacement(idxs, seed=42, step=17, group_ordinal=3)

    assert first == second
    assert first in idxs
    assert {
        select_rescue_replacement(idxs, seed=42, step=17, group_ordinal=ordinal)
        for ordinal in range(256)
    } == set(idxs)


def test_grpo_routing_replaces_one_row_and_disables_fill():
    idxs = list(range(8))
    dst = select_rescue_replacement(idxs, seed=42, step=1, group_ordinal=0)
    responses = torch.arange(32).reshape(8, 4)
    original = responses.clone()
    winner = torch.tensor([101, 102, 103, 104])
    uids = np.array(["same-group"] * 8, dtype=object)

    responses[dst] = winner
    fill_group_mask = torch.ones(8)
    fill_correct_mask = torch.zeros(8)
    fill_first_token_mask = torch.zeros(8, 4)
    rescued_group_mask = torch.zeros(8)
    forced_token_mask = torch.zeros(8, 4)
    mark_rescued_group_masks(
        idxs=idxs,
        dst=dst,
        prefix_len=0,
        train_rescued_with_grpo=True,
        fill_group_mask=fill_group_mask,
        fill_correct_mask=fill_correct_mask,
        fill_first_token_mask=fill_first_token_mask,
        rescued_group_mask=rescued_group_mask,
        rescue_forced_token_mask=forced_token_mask,
    )

    changed = (responses != original).any(dim=1)
    assert changed.sum().item() == 1
    assert changed[dst]
    assert torch.equal(responses[dst], winner)
    assert np.all(uids == "same-group")
    assert fill_group_mask.sum().item() == 0
    assert fill_correct_mask.sum().item() == 0
    assert fill_first_token_mask.sum().item() == 0
    assert rescued_group_mask.sum().item() == 8
    assert forced_token_mask.sum().item() == 1
    assert forced_token_mask[dst, 0].item() == 1


def test_historical_fill_routing_remains_unchanged():
    fill_group_mask = torch.ones(8)
    fill_correct_mask = torch.zeros(8)
    fill_first_token_mask = torch.zeros(8, 4)
    rescued_group_mask = torch.zeros(8)
    forced_token_mask = torch.zeros(8, 4)

    mark_rescued_group_masks(
        idxs=list(range(8)),
        dst=5,
        prefix_len=1,
        train_rescued_with_grpo=False,
        fill_group_mask=fill_group_mask,
        fill_correct_mask=fill_correct_mask,
        fill_first_token_mask=fill_first_token_mask,
        rescued_group_mask=rescued_group_mask,
        rescue_forced_token_mask=forced_token_mask,
    )

    assert fill_group_mask.sum().item() == 8
    assert fill_correct_mask.tolist() == [0, 0, 0, 0, 0, 1, 0, 0]
    assert fill_first_token_mask[5, 1].item() == 1
    assert rescued_group_mask.sum().item() == 8
    assert forced_token_mask.sum().item() == 0


def test_revived_group_gets_expected_grpo_advantages():
    rewards = torch.zeros(8, 4)
    rewards[3, -1] = 1.0
    response_mask = torch.ones_like(rewards)
    index = np.array(["same-group"] * 8, dtype=object)

    advantages, _ = compute_grpo_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=response_mask,
        index=index,
        norm_adv_by_std_in_grpo=False,
    )

    assert torch.allclose(advantages[3], torch.full((4,), 0.875))
    loser_rows = torch.cat([advantages[:3], advantages[4:]])
    assert torch.allclose(loser_rows, torch.full_like(loser_rows, -0.125))


def test_nonempty_prefix_marks_the_complete_prefilled_head():
    forced_token_mask = torch.zeros(1, 5)
    mark_rescued_group_masks(
        idxs=[0],
        dst=0,
        prefix_len=2,
        train_rescued_with_grpo=True,
        fill_group_mask=torch.ones(1),
        fill_correct_mask=torch.zeros(1),
        fill_first_token_mask=torch.zeros(1, 5),
        rescued_group_mask=torch.zeros(1),
        rescue_forced_token_mask=forced_token_mask,
    )

    assert forced_token_mask.tolist() == [[1, 1, 1, 0, 0]]


def test_prefilled_head_rollout_probability_has_unit_is_weight():
    old_log_probs = torch.tensor([[-0.2, -0.4, -0.6, -0.8]])
    rollout_log_probs = torch.tensor([[-9.0, -8.0, -7.0, -1.0]])
    forced_mask = torch.tensor([[1, 1, 1, 0]])
    response_mask = torch.ones_like(old_log_probs)
    data = DataProto.from_single_dict(
        {
            "old_log_probs": old_log_probs.clone(),
            "rollout_log_probs": rollout_log_probs.clone(),
            "rescue_forced_token_mask": forced_mask,
        }
    )

    count = neutralize_rescue_forced_log_probs(data)

    assert count == 3
    assert "rescue_forced_token_mask" not in data.batch
    assert torch.equal(data.batch["rollout_log_probs"][0, :3], old_log_probs[0, :3])
    assert data.batch["rollout_log_probs"][0, 3].item() == rollout_log_probs[0, 3].item()
    assert response_mask.sum().item() == 4

    weights, _, _ = compute_rollout_correction_and_rejection_mask(
        old_log_prob=data.batch["old_log_probs"],
        rollout_log_prob=data.batch["rollout_log_probs"],
        response_mask=response_mask,
        rollout_is="token",
        rollout_is_threshold=2.0,
        rollout_rs=None,
    )
    assert torch.equal(weights.batch["rollout_is_weights"][0, :3], torch.ones(3))


def test_missing_rollout_log_probs_needs_no_neutralization():
    data = DataProto.from_single_dict(
        {
            "old_log_probs": torch.tensor([[-0.2, -0.4]]),
            "rescue_forced_token_mask": torch.tensor([[1, 0]]),
        }
    )

    assert neutralize_rescue_forced_log_probs(data) == 0
    assert "rescue_forced_token_mask" not in data.batch


def test_rescued_group_grpo_rejects_rollout_correction_bypass():
    validate_rescue_rollout_correction_mode(bypass_mode=False, rescue_grpo_enabled=True)

    try:
        validate_rescue_rollout_correction_mode(bypass_mode=True, rescue_grpo_enabled=True)
    except ValueError as exc:
        assert "bypass_mode must be False" in str(exc)
    else:
        raise AssertionError("Expected incompatible bypass mode to be rejected")
