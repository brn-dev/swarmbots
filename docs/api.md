# Benchmark Python API

The `swarmbots` Python API lists registered tasks, creates parallel environments, evaluates custom policies, and records videos. These operations are independent of the included learning baselines. The [scenario catalog](scenarios.md) describes the tasks, and the [benchmark protocol](benchmark_protocol.md) defines the conditions for comparing policies.

## Registry

The following example lists each task's ID, maturity, and description, then retrieves the evaluation settings for Climb.

```python
from swarmbots import CORE_BENCHMARK_IDS, get_benchmark_spec, list_benchmarks

for spec in list_benchmarks():
    print(spec.id, spec.maturity, spec.description)

print(CORE_BENCHMARK_IDS)
spec = get_benchmark_spec("SwarmBots-Climb-v0")
print(spec.maturity, spec.episode_length, spec.supports_success_metric)
```

`CORE_BENCHMARK_IDS` contains the eight core tasks. `ALL_BENCHMARK_IDS` contains all 18 registered tasks. SwarmBots maintains its own registry, and `swarmbots.make_env` constructs an environment from a registered ID.

`BenchmarkSpec.maturity` and `spec.to_dict()["maturity"]` indicate whether a task is in alpha or beta. The benchmark as a whole remains in alpha. Inclusion in the core suite does not imply that a task has been validated. [Scenario maturity and versioning](scenarios.md#scenario-maturity-and-versioning) describes the testing criteria and version identifiers.

The command-line interface provides the same task descriptions and maturity labels.

```bash
swarmbots list
swarmbots list --json
swarmbots describe SwarmBots-Climb-v0
```

## Create and step an environment

`make_env` creates a vector environment for a registered task. In this example, 256 Climb simulations run in parallel on a CUDA device. After the reset, each simulation advances by one control step with all actions set to zero.

```python
import torch
from swarmbots import make_env

env = make_env("SwarmBots-Climb-v0", num_envs=256, device="cuda", seed=42)
try:
    observations, info = env.reset(seed=42)
    actions = {
        key: torch.zeros(space.shape, device=env.device)
        for key, space in env.action_space.items()
    }
    observations, rewards, terminations, truncations, info = env.step(actions)
finally:
    env.close()
```

For a small development run, `num_envs=2, device="cpu"` selects two worlds on the CPU. CPU simulation is considerably slower than CUDA simulation. The [GPU setup](gpu_setup.md) guide describes the requirements for larger batches.

`env.single_observation_space` and `env.single_action_space` describe one world. The corresponding spaces without `single_` add a leading dimension for the parallel worlds.

| Field | Meaning | Typical dimensions |
| --- | --- | --- |
| `local_obs` | Each robot's public observations | `(worlds, agents, features)` |
| `global_obs` | Public task information | `(worlds, features)` |
| `agent_mask` | Active robot slots; exclude inactive padding | `(worlds, agents)` |
| `hidden_local_vars`, `hidden_global_vars` | Privileged training/diagnostic information; exclude from actors | Per-agent or per-world |
| `actuators`, `connectors` | Per-agent action tensors | `(worlds, agents, actions)` |
| Rewards, terminations, truncations | Team outcome for each world | `(worlds,)` |

The selected task's spaces define exact dimensions and action bounds. The [observation contract](scenarios.md#observation-contract) and [action contract](scenarios.md#action-contract) describe field meanings.

`make_env` forwards `scenario_kwargs` to the registered scenario factory and all remaining keyword arguments to `MJWSwarmBotsVectorEnv`. `make_scenario(benchmark_id, seed=..., **scenario_kwargs)` constructs the scenario alone. Overrides define a custom task variant and must accompany its reported results.

## Gymnasium compatibility

The environment subclasses Gymnasium's `VectorEnv` and follows Gymnasium's conventions for spaces and the return values of `reset()` and `step()`. Autoreset defaults to `SAME_STEP`. External learners can also use `NEXT_STEP`.

Observations, rewards, termination flags, and truncation flags are PyTorch tensors on `env.device`. The environment accepts actions as dictionaries of batched tensors and returns tensors and nested dictionaries in `info`.

Some Gymnasium wrappers and training libraries assume that the environment returns NumPy arrays. These wrappers, including `gymnasium.wrappers.vector.RecordEpisodeStatistics`, cannot process the returned tensors directly. Integration requires code that works with tensors or an adapter that handles device transfers, nested values, and terminal observations. Converting CUDA tensors to CPU NumPy arrays introduces data transfers and synchronization in the rollout loop.

The built-in evaluator works directly with tensors. CUDA environments compile tensor operations by default. The [GPU setup guide](gpu_setup.md) describes the compiler requirements.

## Integrate a custom learner

The [standalone PyTorch PPO example](../examples/README.md#train-without-the-included-learning-framework) implements a minimal training loop independently of `swarmbots.learn`. It constructs the environment, samples squashed Gaussian actions, masks inactive agents, stores rollouts, estimates advantages, and updates the model parameters. Both the actor and the critic use only public observations. The evaluator accepts the resulting model directly.

The example also shows how to retain observations when the environment reuses buffers, bootstrap from terminal observations at time limits, and handle temporal traces across autoresets. Libraries that expect NumPy arrays require the adapter described above.

## Episode lifecycle

When an episode ends, the default `SAME_STEP` autoreset returns the initial observation of the next episode. The terminal observation is in `info["final_obs"]` for each world selected by `info["_final_obs"]`. For a truncation, the learner bootstraps from the terminal observation. For a termination, it omits the bootstrap term.

An external learner can select [Gymnasium's `NEXT_STEP` lifecycle](https://farama.org/Vector-Autoreset-Mode) when constructing the environment.

```python
from gymnasium.vector import AutoresetMode
from swarmbots import make_env

env = make_env(
    "SwarmBots-Climb-v0", num_envs=256, device="cuda",
    autoreset_mode=AutoresetMode.NEXT_STEP,
)
```

In `NEXT_STEP` mode, the last step of an episode returns its terminal observation directly and omits `final_obs` and `_final_obs`. On the following `step()` call, the environment resets only the worlds that finished. For those worlds, it ignores the supplied actions and returns initial observations, zero rewards, and false termination and truncation flags. Other worlds advance normally.

A reset alone does not advance the simulation by a control step. External learners must therefore exclude reset-only entries from transition storage. An explicit partial reset cancels pending autoresets only for the selected worlds.

`env.autoreset_mode`, `env.metadata["autoreset_mode"]`, and `env.get_settings()["autoreset_mode"]` identify the selected mode. The settings store its string value (`"SameStep"` or `"NextStep"`). The constructor accepts either the matching enum or its string value. SwarmBots does not support `DISABLED` autoreset. The included learners require `SAME_STEP` and reject `NEXT_STEP` environments.

Observation tensors may share storage with environment buffers. Retaining an observation across calls to `step()` or `reset()` requires cloning the tensor.

Every reset allows the physics simulation to settle before returning observations. Settling consumes no control steps and contributes nothing to episode return. With the same configuration and backend, `reset(seed=...)` reproduces the initial sampling. Numerical trajectories may still differ between devices.

A partial reset with `options={"reset_mask": mask}` preserves unselected worlds. Disabling settling with `scenario_kwargs={"reset_settle_time": 0.0}` creates a custom task variant.

## Policy evaluation

The evaluator accepts any callable with the signature below. The action variables stand for the model's bounded outputs, which must match the task's batched action spaces.

```python
from collections.abc import Mapping
import torch

def policy(
    observations: Mapping[str, torch.Tensor],
    episode_starts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "actuators": actuator_actions,
        "connectors": connector_actions,
    }
```

The tensors remain on the environment device. For each world, `episode_starts` is true on the initial call and on the first call after an autoreset. Recurrent policies use this mask to reset their state independently in each world.

The following call evaluates the policy on PO Wall Medium with a single seed.

```python
from swarmbots import evaluate_policy

result = evaluate_policy(
    policy,
    "SwarmBots-POWallMedium-v0",
    num_envs=256,
    num_episodes=256,
    seed=1000,
    action_mode="deterministic",
    policy_metadata={"name": "my-policy", "checkpoint": "checkpoints/final.pt"},
)
print(result.to_dict())
```

The evaluator passes only `local_obs`, `global_obs`, and `agent_mask` to the policy. A centralized or partially centralized actor may combine these public inputs across agents within a world. A decentralized actor processes each agent's observations separately. All three architectures are permitted, and none may use privileged observation fields.

The evaluator runs the policy under `torch.inference_mode()`. A trained neural network also requires `policy.eval()` and frozen observation normalization. The evaluator cannot configure an arbitrary callable's action distribution, so `action_mode` only records the configured mode. If a task defines success but omits `info["success"]`, the evaluator raises an error.

Only the first episode in each world contributes to the result. The evaluator orders episodes by world index regardless of when they finish. It requires `num_episodes <= num_envs` and creates only as many worlds as there are requested episodes. Recurrent policies must continue to reset state according to `episode_starts` even in worlds that have already completed their first episode.

A full protocol report combines the results of five such evaluations, one per seed.

## Five-seed report

The following command evaluates the included uniform-random policy as a stochastic baseline and writes a JSON report.

```bash
.venv/bin/python examples/evaluate_random_policy.py SwarmBots-WallEasy-v0 --device cuda --output runs/wall-random.json
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe`. The default run uses 256 worlds for each seed from `1000` through `1004`. The options `--num-envs 2 --seeds 1000 --device cpu` select a smaller development run. Even a few CPU episodes can run slowly, so the CLI smoke test is preferable for installation checks.

The JSON report includes all raw episode values and metadata for each seed. It summarizes returns with the mean and population standard deviation of the five seed-level mean returns. For tasks that define success, it aggregates the five success rates in the same way. The report labels the random policy as stochastic, which excludes it from canonical deterministic-policy results.

To evaluate a trained deterministic policy, adapt the example to load the policy, set `action_mode="deterministic"`, and supply checkpoint metadata. Retain the five-seed loop and aggregation, reinitialize policy state for each seed, and record the benchmark commit with `--source-revision`. The [protocol](benchmark_protocol.md) specifies the reporting requirements.

The [saved-checkpoint report recipe](learning.md#five-seed-report-from-a-saved-checkpoint) shows the complete procedure for a trained SwarmBots baseline, from loading the checkpoint to aggregating the five results and exporting JSON.

In sweeps over many task shapes or world counts, running each configuration in a separate process avoids exhausting PyTorch's compilation cache. Each process should close its environments after evaluation.

## Deferred stepping

`step(actions)` advances the environment in one call. On CUDA, splitting the call into `begin_step(actions)` and `end_step()` allows work on the host to overlap with device execution. Environment operations follow the active PyTorch stream.

## Recording

`swarmbots.record_policy(policy, benchmark_id, video_folder=...)` records any benchmark policy callable. `swarmbots.learn.record_checkpoint(...)` loads and records a checkpoint from an included learning preset. The `swarmbots record` command and `examples/record_policy.py` provide access to these helpers. The [recording guide](recording.md) includes examples for checkpoints and custom policies and describes the camera, episode, and rendering options.

For a custom rollout, call `env.start_video_recording(...)` before the first step. Recordings support qualitative inspection and incur additional rendering and encoding costs.

## Reference learning baselines

The [learning guide](learning.md) covers included presets, training, and checkpoint continuation. `as_benchmark_policy(trainer)` adapts those actors to the evaluator's policy interface and freezes observation normalization.
