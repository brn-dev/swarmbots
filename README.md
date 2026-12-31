# SwarmBots

[Project website](https://swarmbots.dev/) · [Documentation](https://docs.swarmbots.dev/) · [Experiment results](https://results.swarmbots.dev/) · [Policy diagrams](https://docs.swarmbots.dev/methods/?variant=tmasac#layers)

SwarmBots is a **GPU-vectorized multi-agent reinforcement-learning benchmark for simulated self-assembling modular robots**. Policies control movement and physical connections: identical robots can move independently, join into load-bearing structures, and separate again during an episode.

The benchmark studies how a team learns to move, assemble, and manipulate objects when its physical connections are part of the control problem. It combines cooperative locomotion, exploration under partial observability, and payload transport in a shared simulation and evaluation interface.

| Wall traversal | Finding a hidden opening |
| --- | --- |
| ![SwarmBots wall traversal](https://raw.githubusercontent.com/brn-dev/swarmbots/main/docs/assets/wall.gif) | ![SwarmBots finding an opening](https://raw.githubusercontent.com/brn-dev/swarmbots/main/docs/assets/find-opening.gif) |

**SwarmBots is alpha and under active development.** Task difficulty, rewards, and success conditions may change. Wall, PO-wall, and FindOpening scenarios are beta after extensive internal testing; other scenarios are alpha. [Scenario maturity and versioning](https://docs.swarmbots.dev/scenarios/#scenario-maturity-and-versioning) explains testing confidence and comparability across versions.

## Research goals and capabilities

SwarmBots provides tasks for studying coordination through both learned actions and changing physical structures:

| Research direction | Benchmark capabilities |
| --- | --- |
| Learning physical cooperation | Articulated robots with load-bearing connections that can form and break during an episode |
| Memory and exploration | Hidden walls and openings that require acting with incomplete task information |
| Multi-agent policy design | Public per-agent observations, shared task observations, active-agent masks, and privileged information for training critics |
| Cooperative manipulation | Single- and multiple-payload transport, obstacle traversal, and assigned delivery goals |
| Comparing learning methods | GPU-vectorized MuJoCo Warp environments, a common evaluator, baseline RL algorithms, learning curves, and video recording |

Actors may be centralized or decentralized; their access to other agents' public observations is part of the experimental design. Registered tasks sample four- and five-unit assemblies from a fixed morphology pool. The canonical protocol evaluates that population; separate pools support custom generalization studies.

## Task suite

There are **18 registered tasks**, with eight forming the core evaluation suite. Names below expand to `SwarmBots-<name>-v0`.

| Task family | Names | Challenge |
| --- | --- | --- |
| Wall traversal | `WallEasy`, `WallMedium`, `WallHard`, `WallMixed` | Whole-swarm traversal over a fixed wall or a wall with a sampled height |
| Partially observed walls | `POWallEasy`, `POWallMedium`, `POWallHard` | Traversal over a randomized hidden wall |
| Exploration | `FindOpening` | Hidden-passage discovery and traversal |
| Bridge traversal | `Bridge` | Crossing a narrow movable bridge |
| Climbing and navigation | `Climb`, `VerticalReach`, `MoveToGoal` | Reaching platform, elevated, or planar goals |
| Payload transport | `PayloadPlane`, `PayloadStep`, `DualPayloadPlane`, `PayloadGoal`, `PayloadGoalSequence`, `MultiPayloadGoal` | Cooperative object transport and delivery |

The [scenario catalog](https://docs.swarmbots.dev/scenarios/) lists exact IDs, observations, and success criteria. `swarmbots describe <benchmark-id>` prints a task summary. The [benchmark protocol](https://docs.swarmbots.dev/benchmark-protocol/) defines the core suite and reporting procedure.

The [results site](https://results.swarmbots.dev/) reports preliminary experiments and per-seed scores. The [results repository](https://github.com/brn-dev/swarmbots-results) contains the underlying data.

## Install

SwarmBots requires **Python 3.11 or later**. An NVIDIA GPU with CUDA is strongly recommended for training and evaluation. Small development runs can also use the CPU.

The following commands clone the repository, including the example scripts, and install the locked dependencies with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/brn-dev/swarmbots.git
cd swarmbots
uv sync --locked
```

On Windows and Linux, `uv sync --locked` installs a CUDA build of PyTorch and a matching version of Triton. By default, the environment compiles tensor operations during CUDA training and evaluation. This requires the driver and compiler configuration described in [GPU setup](https://docs.swarmbots.dev/gpu-setup/). Policy compilation is optional.

For an existing Python project, the following command adds the published alpha release.

```bash
uv add "swarmbots==0.1.0a5"
```

See the [versioned documentation](https://github.com/brn-dev/swarmbots/tree/v0.1.0a5/docs) for the published package.

**On Windows, the PyPI installation selects CPU-only PyTorch by default.** The checkout's CUDA configuration does not carry over to other projects. The [GPU setup guide for the published package](https://docs.swarmbots.dev/gpu-setup/#using-the-published-package) explains how to select the CUDA dependencies in the application project.

## Quick start

From the repository root, the following commands list the registered tasks and run two WallEasy simulations in parallel on the GPU.

```bash
.venv/bin/swarmbots list
.venv/bin/swarmbots smoke SwarmBots-WallEasy-v0 --device cuda --num-envs 2
```

The equivalent Windows commands use the executable in `.venv\Scripts`.

```powershell
.\.venv\Scripts\swarmbots.exe list
.\.venv\Scripts\swarmbots.exe smoke SwarmBots-WallEasy-v0 --device cuda --num-envs 2
```

A successful smoke test prints a JSON summary after stepping the environment. The option `--device cpu` runs the check on the CPU. On CUDA, `--compiled` also tests the compiler setup. The first run can take longer while the kernels compile.

## Integrate a custom learner

The environments and evaluator work independently of the included learners. Create a vector environment and apply a batch of actions:

```python
import torch
from swarmbots import make_env

env = make_env("SwarmBots-WallEasy-v0", num_envs=2, device="cuda", seed=42)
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

Observations and actions are batched PyTorch tensors on the simulation device. Policies receive robot observations, public task information, and an active-agent mask. Actors may combine public observations across agents; privileged fields are reserved for training critics and diagnostics.

SwarmBots uses Gymnasium spaces and step conventions, with immediate autoreset when an episode ends. Libraries and wrappers expecting NumPy arrays need an adapter. The [Python API guide](https://docs.swarmbots.dev/api/) explains tensor fields and episode handling. The [standalone PPO example](https://docs.swarmbots.dev/examples/#train-without-the-included-learning-framework) provides a complete PyTorch training loop independent of the included learning framework.

## Baseline reinforcement learning algorithms

SwarmBots includes a suite of **PPO, MAPPO, MAT, SAC, DDPG, and TD3-based learners**, with attention-based and decentralized actors, Deep Set and transformer critics, and recurrent variants. Fixed model-size tiers and optional next-observation prediction (NOP) support architecture and auxiliary-objective comparisons. The [learning guide](https://docs.swarmbots.dev/learning/) lists presets, training settings, and differences from the original methods; the [model reference](https://docs.swarmbots.dev/policy-parameters/model-scale/#experimental-comparisons) explains controlled comparison pairs.

The checkout includes a script that trains a baseline, evaluates it, and records videos:

```bash
.venv/bin/python examples/train_policy.py SwarmBots-WallEasy-v0 --variant mappo__deepset_critic --run-dir runs/first-mappo
```

On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

The default run trains on CUDA for ten million environment transitions using 1,024 parallel worlds, evaluates one seed, and records two episodes. The presets are starting configurations, not published reference scores. Training targets high CUDA parallelism; 1,024 worlds are the recommended starting workload. `--total-timesteps` sets the training budget, `--model-scale` selects the model size, and `--eval-envs` controls evaluation parallelism.

This example saves to `runs/first-mappo/`, which must not already exist. Without `--run-dir`, each invocation creates a separate directory under `runs/`. Outputs include:

| Output | What it is for |
| --- | --- |
| `log.csv` or its compressed counterpart | Training progress and metrics |
| `run_metadata_*.json` | Configuration and runtime information |
| `models/*.pt` | Saved checkpoints for continuation or recording |
| `evaluation.json` | Evaluation episodes and summary scores |
| `videos/*.mp4` | Qualitative inspection of the trained policy |

The [runnable examples](https://docs.swarmbots.dev/examples/) cover other presets and command options. The learning guide also covers [Python training and checkpoint continuation](https://docs.swarmbots.dev/learning/#continue-a-checkpoint), while [log plotting](https://docs.swarmbots.dev/log-plotting/) covers learning curves.

## Evaluate and record

The evaluator accepts a callable `policy(observations, episode_starts)` returning `actuators` and `connectors` tensors. Given a trained callable `policy`, evaluate one task and seed:

```python
from swarmbots import evaluate_policy

result = evaluate_policy(
    policy,
    "SwarmBots-WallEasy-v0",
    num_envs=256,
    num_episodes=256,
    seed=1000,
    device="cuda",
    action_mode="deterministic",
)
print(result.mean_return, result.success_rate)
```

Configure evaluation mode, deterministic actions, and frozen normalization before evaluation; `action_mode` only records that configuration. For included baselines, `from swarmbots.learn import as_benchmark_policy` provides an adapter: `policy = as_benchmark_policy(trainer, deterministic=True)`, where `trainer` comes from [Python training or checkpoint continuation](https://docs.swarmbots.dev/learning/). Create a fresh adapter for each evaluation.

[Protocol 0.1](https://docs.swarmbots.dev/benchmark-protocol/) defines comparable scores using unmodified tasks, seeds `1000`–`1004`, and 256 first episodes per seed, for **1,280 episodes per task**. Reports contain per-task return and success where defined, mean and standard deviation across seed-level results, and the package version, Git commit, checkpoint, and training budget. Evaluation samples the registered morphology pool; it does not test unseen morphologies.

`swarmbots record <benchmark-id> --checkpoint <path> --variant <variant>` records a saved checkpoint. The [recording guide](https://docs.swarmbots.dev/recording/) covers complete commands and video options.

## Documentation and support

The [documentation](https://docs.swarmbots.dev/) covers setup, training, custom policies, evaluation, recording, and plotting. The [methods guide](https://docs.swarmbots.dev/methods/?variant=tmasac#layers) pairs architecture diagrams with layer dimensions and parameter counts for each model size. [Command-line tools](https://docs.swarmbots.dev/tools/) also inspect policy sizes and generate diagrams locally.

[GitHub issues](https://github.com/brn-dev/swarmbots/issues) and email to Dominik Baron at [dominik.b4ron@gmail.com](mailto:dominik.b4ron@gmail.com) are the channels for bug reports and task-design feedback. Reports are most useful with the task ID, version or commit, command, seed, and observed behavior.

## Citation

Software citation metadata for the version used in an experiment is available in [CITATION.cff](https://github.com/brn-dev/swarmbots/blob/main/CITATION.cff).

The benchmark and policy designs are described in Dominik Baron (2026), *SwarmBots: a GPU-accelerated multi-agent continuous control benchmark with transformer baselines*, master's thesis, Johannes Kepler University Linz ([published thesis](https://resolver.obvsg.at/urn:nbn:at:at-ubl:1-108602), [source and supplementary material](https://github.com/brn-dev/msc-thesis-swarmbots-qcx-tmasac-nop-smb)).

The included learners adapt the original algorithms to a shared team objective. The [method differences](https://docs.swarmbots.dev/learning/#differences-from-the-original-multi-agent-methods) affect comparisons with original implementations. The [references guide](https://docs.swarmbots.dev/references/) links each learner to its source papers and compares SwarmBots with related benchmarks. Reusable entries are available in [references.bib](https://github.com/brn-dev/swarmbots/blob/main/references.bib).

## License

SwarmBots is released under the [Apache License 2.0](https://github.com/brn-dev/swarmbots/blob/main/LICENSE).
