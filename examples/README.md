# Examples

The examples run from the repository root after [installation from source](../README.md#install). CUDA is recommended for training and evaluation. The [GPU setup guide](../docs/gpu_setup.md) describes the prerequisites and verification steps.

The commands invoke the virtual environment's Python interpreter directly, so the environment does not need to be activated. The interpreter path is `.venv/bin/python` on Linux and `.\.venv\Scripts\python.exe` on Windows. Every script supports `--help`.

## Train, evaluate, and record a preset

The following command trains a MAPPO policy on WallEasy, evaluates it, and records two episodes.

```bash
.venv/bin/python examples/train_policy.py SwarmBots-WallEasy-v0 --variant mappo__deepset_critic --run-dir runs/first-mappo
```

The equivalent Windows command uses the same training settings.

```powershell
.\.venv\Scripts\python.exe examples/train_policy.py SwarmBots-WallEasy-v0 --variant mappo__deepset_critic --run-dir runs/first-mappo
```

By default, the script collects ten million environment transitions across 1,024 parallel CUDA simulations. It then evaluates the policy with deterministic actions at seed `1000` and records video at 640 × 480. This training budget may be too short for the policy to solve the task.

The recommended starting point is 1,024 parallel simulations. For off-policy methods, the default batch size and replay settings yield eight replay updates per collection step at this level of parallelism. Reducing the number of simulations can result in a fractional number of updates. If this causes an error, increase `--num-envs` to a compatible value such as `--num-envs 1024`.

| Path under `runs/first-mappo/` | Contents |
| --- | --- |
| `log.csv` or its compressed counterpart | Learning curves and diagnostics |
| `run_metadata_*.json` | Training seed, construction and resolved settings, source provenance, and machine information |
| `models/` | Checkpoints; the final file ends in `_steps_final.pt` |
| `evaluation.json` | Evaluation summary, individual episodes, and metadata |
| `videos/` | MP4 recordings |

An explicit `--run-dir` must not already exist. Without this option, each run gets a new directory under `runs/<benchmark-id>/<variant>/<scale>/seed-<seed>/`, even when the configuration is unchanged. The [Python continuation workflow](../docs/learning.md#continue-a-checkpoint) resumes training from a checkpoint.

The next examples use different [learning presets](../docs/learning.md#select-a-variant-and-task) on WallEasy and PO Wall Medium.

```bash
.venv/bin/python examples/train_policy.py SwarmBots-WallEasy-v0 --variant mat_qcx
.venv/bin/python examples/train_policy.py SwarmBots-WallEasy-v0 --variant tmasac
.venv/bin/python examples/train_policy.py SwarmBots-WallEasy-v0 --variant matd3__deepset_critic
.venv/bin/python examples/train_policy.py SwarmBots-POWallMedium-v0 --variant tmasac__slstm
```

| Option | Effect |
| --- | --- |
| `--total-timesteps 10000000` | Sets the training budget across all worlds |
| `--num-envs 1024` | Sets the default of 1,024 parallel training worlds |
| `--eval-envs 64` | Sets the number of development evaluation worlds |
| `--video-episodes 1` | Sets the number of recorded episodes |
| `--model-scale 2.5M` | Selects a smaller model; other choices are `5M-2L` (default), `5M-3L`, `10M-3L`, `10M-4L`, and `10M-5L` |
| `--no-nop` | Disables auxiliary next-observation prediction |
| `--compile` | Enables policy compilation in addition to the environment's default CUDA compilation |
| `--seed 43` | Sets the training seed |
| `--console-log-level return_success` | Limits console metrics to progress and return/success |
| `--persistent-log-level minimal` | Reduces saved metrics; the default is `full` |

SAC, DDPG, and TD3 collect at least 10,000 transitions before the first optimizer update. Recurrent policies also require enough history to sample sequences. A short run may therefore finish before learning begins. CPU runs use `--device cpu` and can be slow even with few parallel simulations.

The training script evaluates one seed. The [checkpoint evaluation example](../docs/learning.md#five-seed-report-from-a-saved-checkpoint) shows how to evaluate all five protocol seeds and export the scores.

## Evaluate a random policy

```bash
.venv/bin/python examples/evaluate_random_policy.py SwarmBots-WallEasy-v0 --device cuda --output runs/wall-random.json
```

The policy samples actions uniformly at random. The script runs all five protocol seeds and writes episode records, runtime metadata, and aggregate statistics to JSON. The same reporting loop can evaluate a trained policy.

The CPU example uses two parallel simulations and one evaluation seed.

```bash
.venv/bin/python examples/evaluate_random_policy.py SwarmBots-WallEasy-v0 --num-envs 2 --seeds 1000 --device cpu --output runs/random-check.json
```

Full episodes can still be slow on the CPU. The [smoke test](../README.md#quick-start) checks the installation without running a full evaluation.

## Train without the included learning framework

```bash
.venv/bin/python examples/train_standalone_ppo.py SwarmBots-WallEasy-v0 --device cuda
```

The standalone PyTorch implementation of PPO calls the environment API directly, without `swarmbots.learn` or additional dependencies. Its training loop shows how a custom learner uses public observations and active-agent masks, produces bounded actions, collects rollouts, and handles episode boundaries.

By default, training collects one million transitions across 1,024 parallel simulations with 128 steps per rollout. The script prints the mean reward per transition. It does not save checkpoints, evaluation results, or videos. The settings illustrate the API and have not been tuned for benchmark comparisons.

The following command checks the training loop on the CPU with eight transitions.

```bash
.venv/bin/python examples/train_standalone_ppo.py --device cpu --num-envs 2 --total-timesteps 8 --rollout-steps 4
```

The Python example below trains a model and evaluates it on WallEasy. It runs from the repository root because the `examples` modules are only available in the checkout.

```python
from examples.train_standalone_ppo import train
from swarmbots import evaluate_policy

model = train("SwarmBots-WallEasy-v0", device="cuda")
result = evaluate_policy(
    model.act,
    "SwarmBots-WallEasy-v0",
    device="cuda",
    num_envs=256,
    num_episodes=256,
    seed=1000,
    action_mode="deterministic",
)
print(result.mean_return, result.success_rate)
```

The example evaluates one seed. A benchmark report requires the full [evaluation protocol](../docs/benchmark_protocol.md).

## Train recurrent TD3

```bash
.venv/bin/python examples/train_recurrent_td3.py SwarmBots-POWallMedium-v0 --variant tmatd3
.venv/bin/python examples/train_recurrent_td3.py SwarmBots-POWallMedium-v0 --variant tmatd3_dec --recurrent-critic
.venv/bin/python examples/train_recurrent_td3.py SwarmBots-POWallMedium-v0 --variant matd3__deepset_critic
```

These examples train, evaluate, and record a policy with a recurrent actor and sequence replay. For `tmatd3` and `tmatd3_dec`, the `--recurrent-critic` option also gives the critic memory. The same options control the training budget, output directory, model scale, and logging as in the first example.

Reconstructing the policy from a checkpoint requires `policy_kwargs={"td3_recurrent_actor": True}`. A run with `--recurrent-critic` also requires `"td3_recurrent_critic": True`. These settings apply when resuming training, evaluating the policy, or recording a video. The [recording guide](../docs/recording.md#included-baseline-checkpoints) includes the corresponding `--policy-kwargs` command.

## Record an existing policy

The recording command takes the path to the final checkpoint in the run's `models/` directory. Replace the example filename with the saved filename.

```bash
.venv/bin/python examples/record_policy.py SwarmBots-WallEasy-v0 --checkpoint runs/first-mappo/models/model_1000000_steps_final.pt --variant mappo__deepset_critic --output recordings/mappo
```

The saved step count can exceed the requested training budget by one collection batch. The task, model scale, architecture, action distribution, and NOP setting must match the checkpoint. The [recording guide](../docs/recording.md) also covers custom `module:factory` policies.

The [log plotting guide](../docs/log_plotting.md) covers learning curves and seed comparisons. Policy inspection and architecture diagrams are available as [installed command-line tools](../docs/tools.md).
