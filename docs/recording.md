# Policy video recording

The `swarmbots record` command and the checkout script `examples/record_policy.py` save policy rollouts as MP4 videos. The recordings show how robots move, form connections, and interact with obstacles or payloads. The [evaluator](api.md#policy-evaluation) measures episode returns and success rates.

Recording on a headless Linux system requires [EGL/OpenGL libraries](gpu_setup.md#headless-video-recording) in addition to the simulation dependencies. The default CUDA environment also requires a compiler, even when policy compilation is disabled.

## Included-baseline checkpoints

The following command records three episodes from a MAPPO checkpoint on WallEasy. By default, training saves checkpoints in the run's `models/` directory. The task and variant must match those used for training.

```bash
swarmbots record SwarmBots-WallEasy-v0 --checkpoint runs/first-mappo/models/model_1000000_steps_final.pt --variant mappo__deepset_critic --episodes 3 --output recordings/mappo
```

Without an active virtual environment, the executable is `.venv/bin/swarmbots` on Linux or `.\.venv\Scripts\swarmbots.exe` on Windows. The equivalent Windows command below uses the checkout script.

```powershell
.\.venv\Scripts\python.exe examples/record_policy.py SwarmBots-WallEasy-v0 --checkpoint runs/first-mappo/models/model_1000000_steps_final.pt --variant mappo__deepset_critic --episodes 3 --output recordings/mappo
```

The command restores policy weights and observation normalization, records complete episodes, and waits for encoding before printing the output directory. It uses deterministic actions by default and resets recurrent state between episodes.

The recording command does not infer the task, model scale, action distribution, or architecture from checkpoint metadata. The table lists the options needed to reproduce training configurations that differ from the defaults.

| Training choice | Recording option |
| --- | --- |
| Smaller or different fixed scale | `--model-scale 2.5M`, `5M-3L`, `10M-3L`, `10M-4L`, or `10M-5L` |
| NOP disabled | `--no-use-nop` |
| Different action distribution | `--continuous-action-dist predicted_std_gaussian` (or the saved choice) |
| Custom architecture | `--policy-kwargs` with matching settings as a JSON object |
| Custom-width model | `--model-scale custom` plus matching architecture settings |
| Recurrent TD3 actor | `--policy-kwargs '{"td3_recurrent_actor":true}'` |
| Recurrent TD3 actor and critic | `--policy-kwargs '{"td3_recurrent_actor":true,"td3_recurrent_critic":true}'` |

The option `--variant tmatd3` alone constructs a feedforward policy. A checkpoint trained with `train_recurrent_td3.py --variant tmatd3 --recurrent-critic` requires recurrent layers in both the actor and the critic.

```bash
swarmbots record SwarmBots-POWallMedium-v0 --checkpoint checkpoints/recurrent-td3.pt --variant tmatd3 --policy-kwargs '{"td3_recurrent_actor":true,"td3_recurrent_critic":true}' --output recordings/recurrent-td3
```

In Python, `policy_kwargs` accepts the same dictionary when resuming training, evaluating a saved policy, or calling `record_checkpoint`.

If PopArt was customized through training's `algorithm_kwargs`, supply matching `use_popart` through recording's `--policy-kwargs`. Loading requires the current checkpoint format and matching architecture and observation layouts.

## Recording options

| Option | Default and effect |
| --- | --- |
| `--episodes` | 5 completed videos |
| `--parallel` | Up to 4 worlds; additional episodes reuse them |
| `--output` | `recordings/<benchmark-id>/<timestamp>` |
| `--prefix` | Video filename prefix; use a new directory or prefix to avoid replacing videos |
| `--device` | `auto`: CUDA when available, otherwise CPU |
| `--seed` | 1000 |
| `--width`, `--height` | 1280 × 720 |
| `--camera` | `-1` for the scenario camera; names and numeric IDs are accepted |
| `--fps` | 30; changes playback speed, with every control step recorded |
| `--stochastic` | Action sampling instead of deterministic modes |
| `--gsde-reset-episode` | Override the saved gSDE schedule with episode-only noise resets |
| `--gsde-reset-interval STEPS` | Override with noise resets every `STEPS` control steps, plus episode starts |
| `--gsde-reset-probability P` | Override with independent per-agent noise resets each step, with `0 < P < 1` |
| `--compile-policy` | Policy compilation; requires working [GPU setup](gpu_setup.md) |

Stochastic recordings of DDPG and TD3 policies use the exploration noise settings saved in the checkpoint unless `--exploration-noise` overrides them.

For a gSDE checkpoint, stochastic recording starts with fresh noise and follows the saved reset schedule. Noise always refreshes at the start of an episode, including when a simulation starts another episode during the same recording. The mutually exclusive `--gsde-reset-*` options override the schedule and require a gSDE checkpoint. Without an override, the checkpoint must contain its saved schedule.

In this example, the policy resamples noise every six control steps and at the start of each episode.

```bash
swarmbots record SwarmBots-WallEasy-v0 --checkpoint checkpoints/gsde.pt --variant mat_qcx --continuous-action-dist gsde --stochastic --gsde-reset-interval 6
```

The options `--episode-length`, `--scenario-kwargs`, and `--env-kwargs` change the task settings for qualitative inspection. JSON overrides accept scalars and lists. The command `swarmbots record --help` lists all options.

## Custom policy factories

The option `--policy module:function` identifies an importable factory. In this example, the recorder calls `make_policy` from the module `my_policy`.

```bash
swarmbots record SwarmBots-Bridge-v0 --policy my_policy:make_policy --episodes 3 --device cuda
```

The factory receives four keyword arguments and returns a [benchmark policy callable](api.md#policy-evaluation).

```python
import torch

def make_policy(
    *, benchmark_id: str, device: torch.device, seed: int, deterministic: bool,
) -> MyPolicy:
    return MyPolicy(benchmark_id, device=device, seed=seed, deterministic=deterministic)
```

Here, `MyPolicy` stands for the policy class. The factory sets the model to evaluation mode, freezes normalization, and selects deterministic or stochastic actions. The option `--stochastic` passes `deterministic=False` to the factory. The returned callable receives `(observations, episode_starts)` and returns an action dictionary. Only public observations reach the policy.

## Python helpers

For an included baseline, `record_checkpoint` loads the saved policy and records the requested episodes.

```python
from swarmbots.learn import record_checkpoint

video_folder = record_checkpoint(
    "runs/first-mappo/models/model_1000000_steps_final.pt",
    "SwarmBots-WallEasy-v0",
    "mappo__deepset_critic",
    video_folder="recordings/mappo",
    num_episodes=3,
    device="cuda",
)
print(video_folder)
```

The checkpoint path identifies the saved file. The values of `model_scale`, `policy_kwargs`, `use_nop`, and `continuous_action_dist` must match the training configuration.

The Python `gsde_reset_mode` argument accepts `GSDEEpisodeResetMode()`, `GSDEIntervalResetMode(interval=6)`, or `GSDEProbabilityResetMode(probability=0.25)` from `swarmbots.learn.gsde_reset`. It overrides the saved checkpoint schedule.

For a policy already in memory, `record_policy` accepts a benchmark policy callable.

```python
from swarmbots import record_policy
from swarmbots.learn import as_benchmark_policy

video_folder = record_policy(
    as_benchmark_policy(trainer, deterministic=True),
    "SwarmBots-WallEasy-v0",
    video_folder="recordings/mappo",
    num_episodes=3,
    max_parallel_episodes=2,
    device="cuda",
)
```

Here `trainer` is the result of [training from Python](learning.md#train-a-policy). Each recording needs a fresh adapter. The function `record_policy` also accepts custom callables directly. The simulation and the actor can run on different devices.

Both helpers return the output directory after closing the simulator and finishing the video writers. The Python API also accepts scenario configuration objects that cannot be represented by the CLI's JSON options.
