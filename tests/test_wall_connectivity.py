from __future__ import annotations

import pytest
import torch

from swarmbots import make_env
from swarmbots.learn.env_wrappers.learn_wrappers.swarm_bots_learn_env_wrapper import SwarmBotsLearnEnvWrapper
from swarmbots.learn.env_wrappers.torch_task_ep_stats_wrapper import TorchTaskEpisodeStatsWrapper
from swarmbots.mjw_env.mjw_swarm_bots_vector_env import MJWSwarmBotsVectorEnv
from swarmbots.mjw_env.swarm.mjw_homogeneous_swarm import MJWPreConnectedUnitLocationsConfig

pytestmark = pytest.mark.integration


def _make_wall_env(benchmark_id: str = "SwarmBots-POWallMedium-v0", **scenario_kwargs: float) -> MJWSwarmBotsVectorEnv:
    return make_env(
        benchmark_id, num_envs=2, device="cpu", compile_tensor_operations=False,
        settled_reset_buffer_size=0,
        scenario_kwargs={
            "unit_start_locations": MJWPreConnectedUnitLocationsConfig(num_units=2, pool_seeds=(42000,), z_pos=3.0),
            "compile_reward_kernel": False,
            "wall_distance": 1.0,
            **scenario_kwargs,
        },
    )


@pytest.mark.parametrize("weight", [None, -0.003], ids=["default", "penalty"])
def test_wall_isolation_reward_uses_current_connections_without_changing_progress(weight: float | None) -> None:
    options = {} if weight is None else {"units_without_connections_reward_weight": weight}
    env = _make_wall_env(reset_settle_time=0.0, swarm_start_y=0.0, disconnect_potential_threshold=1.0, **options)
    try:
        env.reset(seed=7)
        expected_weight = 0.0 if weight is None else weight
        assert env.get_settings()["scenario"]["units_without_connections_reward_weight"] == expected_weight
        actions = {key: torch.zeros(space.shape) for key, space in env.action_space.items()}
        actions["connectors"][1] = -1.0
        _, reward, terminated, truncated, info = env.step(actions)
        assert not (terminated | truncated).any()
        assert info["connected_steps"].tolist() == [1.0, 0.0]
        expected_penalty = torch.tensor([0.0, expected_weight])
        torch.testing.assert_close(info["reward_terms"]["isolation"], expected_penalty)
        torch.testing.assert_close(reward, info["progress_reward"] + expected_penalty)
        torch.testing.assert_close(reward, sum(info["reward_terms"].values()))
    finally:
        env.close()


@pytest.mark.parametrize("benchmark_id", ["SwarmBots-WallEasy-v0", "SwarmBots-POWallMedium-v0"])
@pytest.mark.parametrize("settle_time", [0.0, 0.01], ids=["raw", "settled"])
def test_wall_diagnostics_survive_partial_reset_and_same_step_success(benchmark_id: str, settle_time: float) -> None:
    # The pair straddles the wall in midair, so translating it keeps the joint intact.
    raw_env = _make_wall_env(benchmark_id, reset_settle_time=settle_time, swarm_start_y=1.0)
    try:
        env = TorchTaskEpisodeStatsWrapper(
            SwarmBotsLearnEnvWrapper(raw_env),
            terminal_info_keys=raw_env.get_settings()["scenario"]["terminal_info_keys"],
        )
        env.reset(seed=7)
        actions = torch.zeros((env.num_envs, env.n_agents, env.action_space.total_agent_action_dim))
        *_, first = env.step(actions)
        assert first["spawn_across"].tolist() == [1.0, 1.0]
        assert not first["success_from_across"].any()
        assert not first["new_pass"].any()

        raw_env.scenario.wall_distance = 2.0
        env.reset(options={"reset_mask": torch.tensor([True, False])})
        root_y = torch.as_tensor(raw_env._metadata.unit_qpos_adr) + 1
        raw_env._qpos[1, root_y] += 1.5
        _, _, terminated, truncated, terminal = env.step(actions)
        assert terminated.tolist() == [False, True]
        assert not truncated.any()
        assert terminal["episode"]["task/connected_steps"].tolist() == [0.0, 2.0]
        for key in ("spawn_across", "success_from_across", "new_pass"):
            assert terminal[key].tolist() == [0.0, 1.0]
            assert terminal["episode"][f"task/{key}"].tolist() == [0.0, 1.0]

        *_, following = env.step(actions)
        assert following["connected_steps"].tolist() == [2.0, 1.0]
        assert not following["spawn_across"].any()
        assert not following["new_pass"].any()
        assert first["connected_steps"].tolist() == [1.0, 1.0]
        assert terminal["connected_steps"].tolist() == [1.0, 2.0]
    finally:
        raw_env.close()
