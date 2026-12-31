"""Gradient paths and optimizer ownership for the public TMASAC encoder."""

from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch
from torch import nn

from swarmbots.learn.algos.off_policy.replay_buffer import OffPolicyReplayBatch
from swarmbots.learn.algos.sac import SAC, SACNOPConfig, SACNOPLatentSource, TMASACPolicy
from swarmbots.learn.algos.world_modeling.next_obs_pred_mixin import NextObsPredConfig
from swarmbots.learn.env_wrappers.learn_wrappers.swarm_bots_learn_env_wrapper import SwarmBotsLearnEnvWrapper
from tests.test_sac_algorithm import _make_bootstrap_batch, _make_env, _make_policy


@pytest.fixture
def env() -> Iterator[SwarmBotsLearnEnvWrapper]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(23)
    wrapped = _make_env()
    try:
        yield wrapped
    finally:
        wrapped.close()
        torch.set_num_threads(previous)


def _shared(env: SwarmBotsLearnEnvWrapper, *, nop: bool = True) -> TMASACPolicy:
    config = _make_policy(env, shared_encoder=True).config
    return TMASACPolicy(env, replace(
        config, joint_shared_encoder=True,
        nop_config=SACNOPConfig(
            enabled=nop, num_next_steps=1, latent_source=SACNOPLatentSource.SHARED_ENCODER,
            nop_latent_dim=8, transition_model_d_model=8, transition_model_nhead=2,
            transition_model_num_layers=1, transition_model_dim_feedforward=16,
            next_obs_pred_config=NextObsPredConfig(local_scalar_target_indices=[0, 1]),
        ),
    ))


def _batch(env: SwarmBotsLearnEnvWrapper) -> OffPolicyReplayBatch:
    batch = _make_bootstrap_batch(env)
    return replace(batch, local_obs=torch.randn_like(batch.local_obs),
                   global_obs=torch.randn_like(batch.global_obs), actions=torch.randn_like(batch.actions))


def _learner(env: SwarmBotsLearnEnvWrapper, policy: TMASACPolicy, *, delay: int = 1, samples: int = 1) -> SAC:
    return SAC(
        policy=policy, env=env, train_device="cpu", replay_storage_device="cpu",
        learning_rate=1e-3, learning_rate_warmup_updates=0, policy_delay=delay, max_grad_norm=None,
        ent_coef=0.2,
        batch_size=2, buffer_capacity_per_env=8, learning_starts=0, rollout_steps_per_iteration=2,
        actor_action_samples=samples, target_action_samples=samples, tau=0.25,
    )


def _has_gradient(module: nn.Module) -> bool:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    assert all(g.isfinite().all() for g in grads)
    return any(g.count_nonzero() for g in grads)


def test_public_features_and_first_action_drive_prediction(env: SwarmBotsLearnEnvWrapper) -> None:
    policy, batch = _shared(env), _batch(env)
    obs = dict(local_obs=batch.local_obs, global_obs=batch.global_obs, agent_mask=batch.agent_mask)
    q1, q2, features = policy.q_values_with_nop_latents(
        **obs, hidden_local_vars=batch.hidden_local_vars, hidden_global_vars=batch.hidden_global_vars,
        actions=batch.actions,
    )
    assert features is not None
    torch.testing.assert_close(features, policy.encode_actor(**obs))
    changed_q, _, changed_features = policy.q_values_with_nop_latents(
        **obs, hidden_local_vars=batch.hidden_local_vars + 1, hidden_global_vars=batch.hidden_global_vars + 1,
        actions=batch.actions,
    )
    assert not torch.equal(q1, changed_q)
    torch.testing.assert_close(features, changed_features)
    (q1.mean() + q2.mean()).backward()
    assert _has_gradient(policy.actor_encoder) and _has_gradient(policy.critic)
    assert not _has_gradient(policy.actor_head)

    policy.zero_grad(set_to_none=True)
    actions = batch.actions.clone().requires_grad_()
    cached, _ = policy.compute_critic_nop_loss(replace(batch, actions=actions), source_latents=changed_features)
    fresh, _ = policy.compute_critic_nop_loss(batch)
    assert cached is not None
    torch.testing.assert_close(cached, fresh)
    cached.backward()
    assert actions.grad is not None and actions.grad.count_nonzero()
    assert _has_gradient(policy.actor_encoder) and _has_gradient(policy.critic_nop)
    assert not _has_gradient(policy.critic) and not _has_gradient(policy.actor_head)
    norms = policy.get_grad_norms()
    assert norms["shared_observation_encoder"] > 0 and norms["actor_encoder"] == 0


@pytest.mark.parametrize("samples", [1, 3])
def test_policy_gradient_only_reaches_encoder_through_actions(
    env: SwarmBotsLearnEnvWrapper, samples: int,
) -> None:
    policy, batch = _shared(env, nop=False), _batch(env)
    learner = _learner(env, policy, samples=samples)
    actions, log_prob, features = learner._sample_replay_actions(batch, update_actor=True)
    assert features is not None
    with learner._frozen_critic():
        q1, q2, _ = learner._actor_forward_phase(
            batch, actions, log_prob.mean(-1), torch.tensor(0.0), shared_latents=features,
        )
    q = (q1 + q2).mean()
    # Compare the full derivative to the action-only chain rule, excluding a direct Q-state gradient.
    dq_da, = torch.autograd.grad(q, actions, retain_graph=True)
    expected, = torch.autograd.grad(actions, features, dq_da, retain_graph=True)
    assert expected.count_nonzero()
    features.retain_grad()
    q.backward()
    torch.testing.assert_close(features.grad, expected)
    assert _has_gradient(policy.actor_encoder) and _has_gradient(policy.actor_head)
    assert not _has_gradient(policy.critic)


def test_joint_step_sums_policy_q_and_prediction_gradients(env: SwarmBotsLearnEnvWrapper) -> None:
    policy, batch = _shared(env), _batch(env)
    learner = _learner(env, policy)
    # Terminations make the Q target equal to the reward, independent of bootstrap samples.
    batch = replace(batch, terminations=torch.ones_like(batch.terminations),
                    truncations=torch.zeros_like(batch.truncations))
    parameters = tuple(policy.actor_encoder.parameters())
    rng = torch.get_rng_state()
    actions, log_prob = policy.action_log_prob(
        local_obs=batch.local_obs, global_obs=batch.global_obs, agent_mask=batch.agent_mask,
    )
    with learner._frozen_critic():
        _, _, actor_loss = learner._actor_forward_phase(batch, actions, log_prob.mean(-1), torch.tensor(0.2))
    _, _, _, q_loss = learner._critic_forward_phase(batch, batch.rewards)
    nop_loss, _ = policy.compute_critic_nop_loss(batch)
    assert nop_loss is not None
    contributions = [torch.autograd.grad(loss, parameters) for loss in (actor_loss, q_loss, nop_loss)]
    assert all(any(g.count_nonzero() for g in grads) for grads in contributions)

    torch.set_rng_state(rng)
    learner._train_step(batch, global_update_idx=0, reuse_critic_nop_latents=True)
    for parameter, a, q, n in zip(parameters, *contributions, strict=True):
        torch.testing.assert_close(parameter.grad, a + q + n)


@pytest.mark.parametrize("wrapped", [False, True])
def test_delayed_joint_step_and_polyak_targets(env: SwarmBotsLearnEnvWrapper, wrapped: bool) -> None:
    policy, batch = _shared(env), _batch(env)
    learner = _learner(env, torch.compile(policy, backend="eager") if wrapped else policy, delay=2, samples=3)
    shared = set(policy.actor_encoder.parameters())
    actor = set(policy.actor_parameters())
    critic = set(policy.critic_parameters())
    assert shared <= critic and not actor & critic
    assert actor | critic == {p for p in policy.parameters() if p.requires_grad}
    assert policy.shared_observation_encoder_target is not None
    targets = [(policy.actor_encoder, policy.shared_observation_encoder_target), (policy.critic, policy.critic_target)]
    for step in (1, 2):
        before = {p: p.detach().clone() for p in policy.parameters()}
        learner._train_step(batch, global_update_idx=step - 1, reuse_critic_nop_latents=True)
        assert any(not torch.equal(p, before[p]) for p in shared)
        assert any(not torch.equal(p, before[p]) for p in actor) == (step == 2)
        assert all(learner.critic_optimizer.state[p]["step"] == step for p in shared)
        for online, target in targets:
            assert not target.training
            for p, t in zip(online.parameters(), target.parameters(), strict=True):
                assert not t.requires_grad and t.grad is None
                torch.testing.assert_close(t, before[t].lerp(p.detach(), learner.tau))
