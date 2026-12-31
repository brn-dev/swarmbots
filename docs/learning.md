# Baseline reinforcement learning algorithms

SwarmBots includes baseline learners based on PPO, MAPPO, MAT, SAC, DDPG, and TD3. Their presets support comparisons of centralized and decentralized actors, attention and Deep Set communication, recurrent memory, and optional next-observation prediction (NOP). Fixed model sizes help control for parameter count across architectures. The [comparison reference](policy_parameters/model_scale.md#experimental-comparisons) identifies which components match and which differences remain.

The `swarmbots.learn` package provides training presets, checkpoint continuation, evaluation adapters, and recording helpers. Presets serve as starting configurations for experiments. They carry no published reference scores, and the benchmark requires no particular preset. The [runnable examples](../examples/README.md) combine training, evaluation, and recording in one script. Custom algorithms can use the separate [benchmark Python API](api.md).

## Train a policy

After [installation](../README.md#install), the following example trains a MAPPO policy on Wall Easy in 1,024 parallel worlds.

```python
from swarmbots.learn import train

trainer = train(
    "SwarmBots-WallEasy-v0",
    "mappo__deepset_critic",
    num_envs=1024,
    device="cuda",
    total_timesteps=1_000_000,
    run_dir="runs/wall-easy/mappo",
)
```

`total_timesteps` counts transitions across all parallel worlds. At the default of 1,024 worlds, each vector step adds 1,024 transitions. This short run checks the training workflow. Improving policy performance may require a larger training budget and hyperparameter tuning.

When `run_dir` is set, `train` saves logs and checkpoints there. A separate directory for each experiment keeps these outputs distinct. At the end of training, the function closes the simulator and returns a trainer that retains the learned policy and observation normalization statistics for evaluation.

## Select a variant and task

The training helpers accept every [registered task](scenarios.md). The function `list_variants()` returns the available policy names.

```python
from swarmbots.learn import list_variants

print(list_variants())
```

| Preset | What it runs |
| --- | --- |
| `ppo` | PPO with a joint multilayer perceptron (MLP) actor |
| `mappo__deepset_critic` | MAPPO with a local MLP actor and a centralized Deep Set critic; privileged inputs enter before critic encoding |
| `mat_orig`, `mat_ind`, `mat_dec` | PPO with autoregressive, independent-head, or decentralized multi-agent transformer (MAT) actors |
| `mat_qcx` | PPO with the query/context autoregressive MAT decoder |
| `mappo__shared` | Per-agent MAPPO encoder shared with a centralized Deep Set critic and the prediction model |
| `mat_ind__shared`, `mat_qcx__shared` | Shared public attention encoder with independent or autoregressive action generation |
| `mat_ind__lstm`, `mat_qcx__lstm` | MAT policies with LSTM memory |
| `maddpg__deepset_critic` | DDPG with a shared per-agent actor and a Deep Set critic |
| `matd3__deepset_critic` | TD3 with a shared per-agent actor and Deep Set critics |
| `masac__deepset_critic` | SAC with a shared per-agent actor and Deep Set critics |
| `tmatd3`, `tmatd3_dec` | TD3 with transformer or decentralized actors and transformer critics |
| `tmasac`, `tmasac_dec` | SAC with transformer or decentralized actors and transformer critics |
| `tmasac__shared` | Feed-forward TMASAC with a public attention encoder shared by the actor, twin critics, and prediction model |
| `tmasac__lstm`, `tmasac__slstm` | TMASAC with recurrent memory |

In the `__shared` presets, the policy, value, and next-observation prediction losses update the same public encoder. The critic receives the encoded features, public global observations, and privileged fields.

In `mappo__shared`, the encoder applies the same network to each agent separately. Only the training branches can combine information across agents. The action head uses neither attention nor pooling.

For architecture comparisons, `list_variants(include_hidden=True)` also lists controls with NOP disabled and presets with gated Deep Set critics (`maddpg__gated_deepset_critic`, `matd3__gated_deepset_critic`, and `masac__gated_deepset_critic`). Training and recording commands accept these exact names.

The [algorithm references](references.md#algorithm-origins) link each learner to its source papers and model diagrams. The [method differences](#differences-from-the-original-multi-agent-methods) explain how these adaptations affect comparisons with original implementations.

## Policy factorization

The joint policy describes how the actor selects one action vector per active robot at each control step. The presets differ in which observations each robot can use and whether the actor samples actions independently given those inputs, samples them in sequence, or computes them deterministically.

| Actor | Inputs for robot *i* | Registered presets |
| --- | --- | --- |
| Independent local samples | Robot *i*'s observation and public task variables | [MAPPO](https://docs.swarmbots.dev/methods/?variant=mappo__deepset_critic#factorization), [MAT-DEC](https://docs.swarmbots.dev/methods/?variant=mat_dec#factorization), [MASAC](https://docs.swarmbots.dev/methods/?variant=masac__deepset_critic#factorization), [TMASAC-Dec](https://docs.swarmbots.dev/methods/?variant=tmasac_dec#factorization) |
| Independent samples given joint observations | Public observations of all active robots and public task variables | [PPO](https://docs.swarmbots.dev/methods/?variant=ppo#factorization), [MAT-IND](https://docs.swarmbots.dev/methods/?variant=mat_ind#factorization), [TMASAC](https://docs.swarmbots.dev/methods/?variant=tmasac#factorization) |
| Autoregressive samples | Joint public observations and actions sampled for earlier active robots in slot order | [Original MAT](https://docs.swarmbots.dev/methods/?variant=mat_orig#factorization), [MAT-QCX](https://docs.swarmbots.dev/methods/?variant=mat_qcx#factorization) |
| Deterministic local actions | Robot *i*'s observation and public task variables | [MADDPG](https://docs.swarmbots.dev/methods/?variant=maddpg__deepset_critic#factorization), [MATD3](https://docs.swarmbots.dev/methods/?variant=matd3__deepset_critic#factorization), [TMATD3-Dec](https://docs.swarmbots.dev/methods/?variant=tmatd3_dec#factorization) |
| Deterministic joint controller | Joint public observations | [TMATD3](https://docs.swarmbots.dev/methods/?variant=tmatd3#factorization) |

For example, MAT-IND and MAT-QCX both use observations from the whole swarm. With those observations fixed, changing the first sampled action leaves the second robot's distribution unchanged in MAT-IND. In MAT-QCX, the first action enters the decoder for the second robot and can change that distribution. The simulator applies all actions together in both cases.

The table describes the preset defaults. Recurrent actors also condition on their memory from earlier steps. Sharing an encoder with the critic does not give the actor access to privileged observations or change the factorization. The [training losses](#training-losses) specify how each learner combines contributions from the robots.

## Training losses

The [methods guide](https://docs.swarmbots.dev/methods/#losses) shows the equations for the selected preset. The coefficients refer to the defaults in `make_training`. Changes to the training configuration can alter both the loss weights and how the learner averages contributions from different robots.

| Learner | How robot actions enter the loss |
| --- | --- |
| [PPO](https://docs.swarmbots.dev/methods/?variant=ppo#losses) | The learner multiplies the active robots' likelihood ratios and clips the product once per team step. |
| [MAPPO](https://docs.swarmbots.dev/methods/?variant=mappo__deepset_critic#losses) and [MAT](https://docs.swarmbots.dev/methods/?variant=mat_qcx#losses) | The learner clips each robot's ratio separately using the same team advantage. The entropy term still uses the joint ratio. |
| [MADDPG](https://docs.swarmbots.dev/methods/?variant=maddpg__deepset_critic#losses), [MATD3](https://docs.swarmbots.dev/methods/?variant=matd3__deepset_critic#losses) and [TMATD3](https://docs.swarmbots.dev/methods/?variant=tmatd3#losses) | The actor maximizes the first critic head's estimate of team value through the current actions of all active robots. |
| [MASAC](https://docs.swarmbots.dev/methods/?variant=masac__deepset_critic#losses) and [TMASAC](https://docs.swarmbots.dev/methods/?variant=tmasac#losses) | The actor uses the lower of two team Q estimates. The entropy term averages log probabilities over active robots within each world. |

When enabled, [next-observation prediction](https://docs.swarmbots.dev/methods/#prediction) adds an auxiliary loss to the PPO objective or the off-policy critic loss. Each target group contributes a separate mean over valid predictions.

## Training defaults

The Python helper and the runnable example share a default policy and hardware configuration. They differ in training budget and in whether evaluation and recording run automatically.

| Setting | `train(...)` | `examples/train_policy.py` |
| --- | --- | --- |
| Policy variant | `mappo__deepset_critic` | `mappo__deepset_critic` |
| Training budget | 100 million transitions | 10 million transitions |
| Parallel training worlds | 1024 | 1024 |
| Device | CUDA | CUDA |
| Training seed | 42 | 42 |
| Model scale | `5M-2L NOP1M` | `5M-2L NOP1M` |
| Policy compilation | Disabled | Disabled |
| Evaluation and videos | Separate evaluation and recording helpers | One evaluation seed, then two videos |

The recommended starting configuration uses 1,024 parallel worlds on CUDA. Small CPU workloads are useful for checking execution and debugging.

Most tasks limit episodes to 500 control steps. At the start of training, the trainer staggers the first episode deadlines evenly across this limit. It schedules either `floor(num_envs / episode_length)` or `ceil(num_envs / episode_length)` endings per step. With 1,024 worlds and a 500-step limit, two or three first episodes are due to end at each step.

Subsequent episodes use the full limit. Early successes or failures can alter the spacing between episode endings. Evaluation and recording use the full episode limit from the start.

CUDA environments compile tensor operations by default, independently of policy compilation. The [GPU setup guide](gpu_setup.md) covers the compiler prerequisites for ordinary CUDA runs.

SAC, DDPG, and TD3 collect at least 10,000 transitions before the first learning update. Recurrent presets use random actions for at least one full sequence of burn-in and learning steps per environment. With the default 1,024 worlds, 32 burn-in steps, and 64 learning steps, this warmup covers 98,304 transitions. During warmup, the policy may take random actions and the logs may omit losses.

## Model scale

The `model_scale` argument selects a fixed network layout. For example, `model_scale="2.5M"` selects the smallest tier.

| Short name | Intended main-policy budget | Auxiliary prediction budget |
| --- | --- | --- |
| `2.5M` | 2.5 million parameters | 0.75 million |
| `5M-2L` (default) | 5 million | 1 million |
| `5M-3L` | 5 million, with deeper attention/Deep Set encoders | 1 million |
| `10M-3L` | 10 million, with three encoder blocks | 2 million |
| `10M-4L` | 10 million, with four encoder blocks | 2 million |
| `10M-5L` | 10 million, with five encoder blocks | 2 million |

Depth labels count blocks in each encoder. For example, a shared policy with a `2L` layout computes the value estimate using two public encoder blocks followed by two private critic blocks.

Feed-forward MAT-QCX uses two autoregressive decoder blocks at every fixed scale. Narrower feed-forward layers in the encoder keep the actor's parameter count close to that of the previous one-block layout. The [fixed-layout reference](policy_parameters/model_scale.md) gives the dimensions and parameter allocation rules.

The core presets enable **next-observation prediction** (NOP) as an auxiliary training objective by default. MAT and MAPPO with independent encoders predict observations from critic features. The `__shared` presets and plain PPO use the shared features that precede the actor and critic heads. Setting `use_nop=False` disables prediction while preserving the main architecture and any sharing between the actor and critic.

By default, the model predicts public local observations as well as public global scalars and rotations, such as payload poses and task goals. In MultiPayloadGoal, payload activity flags exclude inactive records from global losses. For tasks with public global observations, adding global predictors changes the shapes of the NOP tensors in checkpoints. Loading a checkpoint therefore requires the same target configuration.

NOP predicts per-step changes in scalars, angles, and rotations. For binary targets, it predicts the next state of each flag. PPO computes scalar changes in the normalization frame at the start of the prediction so that changes in normalization statistics do not introduce artificial motion. Angle targets require defined connector twists at both endpoints. Custom scalar losses with per-target payload masks must return unreduced losses, such as `nn.MSELoss(reduction="none")`.

The scale names approximate the number of feed-forward parameters. Exact counts and GPU memory requirements also depend on the configuration. Recurrent memory and optional gates add parameters, and targets and optimizer state require additional memory. A smaller scale reduces model and optimizer memory while retaining parallel collection.

Custom widths take effect with `model_scale=None` or the CLI option `--model-scale custom`. Fixed scales take precedence over width overrides. The [model layouts](policy_parameters/model_scale.md) and [parameter inspection guide](policy_parameters/README.md) provide detailed comparisons.

## Customize training

The example below trains MAT-QCX on PO Wall Medium with a smaller model and NOP disabled. Common settings go directly to the training helper. The `algorithm_kwargs` argument specifies learner settings such as the learning rate.

```python
from swarmbots.learn import train

trainer = train(
    "SwarmBots-POWallMedium-v0",
    "mat_qcx",
    num_envs=1024,
    total_timesteps=10_000_000,
    run_dir="runs/po-wall/mat-qcx",
    model_scale="2.5M",
    use_nop=False,
    algorithm_kwargs={"learning_rate": 1e-4},
    learn_kwargs={"log_interval": 10},
)
```

| Argument | Purpose |
| --- | --- |
| `num_envs`, `device`, `seed` | Workload, hardware, and reproducibility |
| `total_timesteps`, `run_dir`, `load_path` | Budget, output location, and checkpoint continuation |
| `model_scale`, `use_nop`, `continuous_action_dist` | Model size, auxiliary prediction, and stochastic action sampling |
| `algorithm_kwargs` | Learner-specific learning rate, batch size, replay, or exploration settings |
| `learn_kwargs` | Logging, saving, W&B configuration, and evaluation hooks |
| `policy_kwargs` | Architecture experiments beyond the presets |
| `scenario_kwargs`, `env_kwargs`, `episode_length` | Custom task or simulator settings; report these as custom variants |
| `compile_modules=True` | Policy compilation after checking [GPU setup](gpu_setup.md) |

Learner options differ across PPO, SAC, and TD3. The [recurrent TD3 example](../examples/README.md#train-recurrent-td3) specifies the recurrent actor and replay settings.

PPO presets collect four vector steps per rollout by default. To specify a total transition count across all worlds, import `StepsRolloutMode` from `swarmbots.learn.algos.ppo.ppo` and pass `algorithm_kwargs={"rollout_mode": StepsRolloutMode(n)}`. Collection rounds the requested `n` transitions up to a whole vector step.

With `sampler_config=None`, the default feed-forward minibatch covers the entire rollout. The default recurrent sequence covers the steps collected in a single world. An explicit sampler configuration takes precedence.

Off-policy learners target 1,024 learning positions per batch by default, independent of the number of environments and the rollout length. Feed-forward learners sample 1,024 transitions. Recurrent learners divide the budget by the effective `learning_steps` and round up to at least one whole sequence. The default 64-step learning horizon therefore yields 16 sequences per update.

An explicit `algorithm_kwargs={"batch_size": ...}` overrides the default. The batch size counts transitions for feed-forward learners and sequences for recurrent learners. Burn-in adds computation without contributing to the number of learning positions scored.

The setting `algorithm_kwargs={"replay_exposure": 8.0}` replaces the constructor's `gradient_steps` setting. After learning begins, it specifies an average of eight scored replay uses per new transition. Each collection cycle performs `replay_exposure × collected_transitions / learning_positions_per_batch` updates. The result must be a positive whole number.

The default configuration collects one step from each of 1,024 worlds and uses batches of 1,024 positions, yielding eight updates per cycle. If a smaller workload produces a fractional update count, increasing `num_envs` to a compatible value resolves it. The ratio excludes burn-in, separate NOP batches, and actor and target update delays. Individual transitions may be replayed different numbers of times.

All registered learning presets default to `gamma=0.99`. At the default control interval of 0.03 seconds, the effective discount horizon is about 100 steps, or three seconds. Setting `algorithm_kwargs={"gamma": ...}` at construction overrides the discount for the learner and for reward normalization when enabled.

Changes to `PPO.gamma` or `PPO.gae_lambda` take effect when the next rollout computes advantages and returns. With PopArt disabled, the reward normalization wrapper estimates the reward scale using its own discount, set at construction.

Off-policy learners update observation and reward statistics throughout training. Replay buffers and transition histories store raw values. Rollout inputs, sampled transitions, burn-in, and NOP windows all use the current normalization statistics. Sampling leaves those statistics unchanged.

The statistics continue to adapt when training resumes from a checkpoint and remain frozen during evaluation. Recurrent burn-in reduces the mismatch caused by changes in policy weights and normalization but only approximates the corresponding recurrent state.

SAC replay diagnostics describe the last minibatch of each training iteration. Action summaries use the stored actions. State-dependent statistics use the current policy at the start of each sampled transition and include only active agents at valid learning positions.

For the default Gaussian policy, `replay_std0` summarizes predicted standard deviations and `replay_act0_ent_normal` measures entropy before the tanh transform. With gSDE, `replay_std0` summarizes the standard deviation parameters of the exploration noise matrix across latent features and actions. Entropy still depends on the state.

Custom environments accept one `TorchFeatureWiseObsNormWrapper` per observation key, so all feature groups for a given key share a wrapper. On CUDA, normalization compiles by default. Setting `compile_tensor_operations=False` on a participating wrapper keeps the combined pass in eager mode. CPU normalization always runs in eager mode.

Recurrent SAC and TD3 allow at most one time-limit truncation per replayed learning sequence. Training requires `episode_length >= learning_steps`. A shorter episode limit raises an error before environment construction. Reducing the learning horizon requires an explicit `learning_steps` override and a compatible `temporal_state_store_interval`.

The truncation limit excludes burn-in, and genuine terminations do not count as time-limit truncations. Other sources of early truncation can still make individual windows ineligible.

The `make_training` helper applies the following defaults to all SAC, DDPG, and TD3 presets, including hidden controls.

| Setting | Shared off-policy default |
| --- | --- |
| Actor/critic optimizer and learning rate | Adam, `5e-5` |
| Actor/critic learning-rate warmup | 500 critic updates, starting at 1% of the base rate |
| Learning positions per batch / replay exposure | 1,024 / 8 scored replay uses per new transition |
| Rollout | One vector-environment step per iteration |
| Discount / target mixing coefficient | `gamma=0.99` / `tau=0.005` |
| Maximum gradient norm | `2.0` |
| Learning starts | `max(10_000, 4 × rollout transitions per iteration)`, raised for recurrent presets to at least `num_envs × (burn_in_steps + learning_steps)` |
| Replay capacity per environment | Twice the episode length, enlarged for learning starts, batch positions and recurrent segment storage |
| NOP when enabled | Three-step prediction, loss coefficient `0.1`, reusing the critic replay batch |

All SAC presets tune the temperature automatically from an initial coefficient of `0.05`. Within each world, SAC averages log probabilities over active agents. The `"auto_0.1"` setting gives a target entropy of `-0.1 × D`, where `D` is the action dimension of one agent. The target is therefore independent of swarm size.

During learning-rate warmup for the actor and critic, the temperature optimizer uses their base learning rate. SAC samples one action for actor evaluation and one for target evaluation. Every critic update includes an actor, temperature, and target update.

DDPG and TD3 both use exploration noise of `0.1`. TD3 updates the actor and targets every two critic updates and uses target smoothing noise of `0.2`, clipped at `0.5`. DDPG uses one critic and updates its actor and targets on every critic update. Both SAC and DDPG use unsmoothed target actions.

SAC, DDPG, and TD3 average the main critic loss across Q heads before adding the NOP loss. This gives the auxiliary coefficient the same relative scale for single and twin critics.

In `tmasac__shared`, the actor and critic losses use the same weights throughout an update. The actor loss differentiates Q through the sampled action only. The critic optimizer applies the combined gradient to the public encoder once per update. The actor optimizer updates the action head and distribution. The target critic has its own moving average of the encoder. Regular TMASAC updates the critic before evaluating the actor loss.

Recurrent SAC and TD3 use 32 burn-in steps and 64 learning steps. They store temporal state snapshots in float16 every 16 steps. Collecting the required history can delay the first update. Even with equal numbers of learning positions, batches can differ in temporal correlation and computational cost. The [experimental comparison details](policy_parameters/model_scale.md#experimental-comparisons) describe these differences. PPO and MAT retain their on-policy rollout, epoch, and learning-rate schedules.

By default, the gated Deep Set presets apply gates to the critic encoder and leave the Q heads ungated. For architecture ablations, `policy_kwargs={"critic_deepset_head_gating": True}` independently enables reception gates on the Q heads. This setting also applies to ordinary Deep Set and transformer off-policy presets.

### Recurrent layer settings

For custom recurrent MAT-IND and MAT-QCX models, `rmat_actor_d_model` sets actor width independently of the critic. `rmat_actor_transformer_ff_config` and `rmat_actor_inter_module_mlp` configure the actor's feed-forward layers.

In `policy_kwargs`, the options `rmat_temporal_model_cls` and `rmat_temporal_model_config` set shared defaults for the temporal layers. Recurrent MAT and TD3 critics can override these defaults independently with `rmat_critic_temporal_model_cls` and `rmat_critic_temporal_model_config`. Each omitted critic option inherits the corresponding shared setting. A single class or configuration applies to every layer. A sequence of per-layer settings must match the encoder's resolved depth.

Fixed-scale MAT actors and critics have matching depths. At `5M-2L`, both have two recurrent layers. The example below specifies a separate configuration for each layer of each network.

```python
from swarmbots.learn.algos.r_mat.temporal_sequence_model import LSTMTemporalSequenceModelConfig

policy_kwargs = {
    "rmat_temporal_model_config": [
        LSTMTemporalSequenceModelConfig(),
        LSTMTemporalSequenceModelConfig(),
    ],
    "rmat_critic_temporal_model_config": [
        LSTMTemporalSequenceModelConfig(),
        LSTMTemporalSequenceModelConfig(),
    ],
}
```

A sequence of per-layer classes follows the same rule. Each configuration must match the selected temporal model. If any layer in a TMASAC temporal stack uses sLSTM, the stack uses the scale's sLSTM memory width. This also applies to mixed and per-layer class sequences. The widths support both the default four heads and an explicit eight-head configuration. Any other head count must divide the selected memory width.

### Logging levels

The default logging level is `minimal` for the console and `full` for CSV and W&B metrics. The `learn_kwargs` argument sets these levels independently.

```python
learn_kwargs = {
    "logging_console_level": "return_success",
    "logging_persistence_level": "minimal",
}
```

| Level | Contents |
| --- | --- |
| `full` | All available metrics and statistics |
| `minimal` | Progress, return/success, core losses, learning rate, and algorithm diagnostics |
| `return_success` | Return/success metrics and progress counters |

Console labels include `steps` (environment transitions), `ret` (return moving average), `succ%` (success moving average in percent), `lr` (learning rate), and `fps` (throughput). Fields appear only when available. Tasks without a success condition do not produce success scores.

For a custom selection of console metrics, `logging_console_keys` accepts a list of metric names. An empty list (`[]`) suppresses metric rows, and `None` shows all metrics. Saved metrics retain their original names. The [plotting guide](log_plotting.md) explains how to list CSV columns and plot the results.

Buffered success rates pool only episodes that report an outcome. The field `ep_success_rate__n` gives the number of episodes contributing to each rate, even at reduced logging levels. If a window contains no reported outcomes, both fields remain empty. Scenario episode counts include every completed episode for that scenario.

PPO's iteration-level clip fraction and approximate KL use all valid likelihood ratios evaluated during the iteration. Minibatches with fewer valid ratios contribute proportionally less. KL early stopping still checks each minibatch before its optimizer step. The automatic learning-rate controller uses the pooled clip fraction.

W&B and interactive prompts are optional. In a checkout, install them with `uv sync --extra wandb --extra prompt`. In an application project, use `uv add "swarmbots[wandb,prompt]==0.1.0a5"`. W&B starts only when explicitly configured through logging options.

The interactive prompt accepts read-only commands, including `show_hps`, `show_id`, `show_run_path`, `pid`, `show_rw`, `eta`, and `record_status`. Semicolons separate multiple commands. The Python equivalent, `trainer.execute_command("show_hps")`, returns whether the inspection succeeded.

Runtime commands cannot change settings, pause or stop training, save checkpoints, or start recordings. Construction options define the training configuration. The Python API provides checkpoint saving and recording.

Before the first update, runs created with `make_training` or `train` record the training seed, construction options, resolved environment and scenario settings, policy and algorithm settings, and source revision.

Source metadata includes the Git commit, a flag indicating uncommitted changes, and a content hash covering those changes in tracked and untracked files. Installations without a Git checkout record an unknown revision. The hash identifies the source state, but reproducing it requires preserving the modified checkout.

## Action distributions

PPO and MAT presets use Signed-Magnitude Beta (`sign_magnitude_beta`) by default. SAC presets use `predicted_std_gaussian`. DDPG and TD3 use deterministic actions with exploration noise during training.

The `continuous_action_dist` argument selects the sampling distribution. PPO supports `sign_magnitude_beta`, `gumbel_softmax_sign_magnitude_beta`, `beta`, `predicted_std_gaussian`, `gsde`, and `squashed_diag_gaussian`. SAC requires differentiable sampling. Its signed-magnitude option is `gumbel_softmax_sign_magnitude_beta`. Reconstructing a checkpoint requires the distribution used during training.

PPO sets the entropy bonus with `algorithm_kwargs={"mc_ent_coef": 1e-3}` by default. A coefficient of `0.0` disables the bonus. SAC presets tune the entropy temperature automatically. For DDPG and TD3, the default exploration setting is `algorithm_kwargs={"exploration_noise": 0.1}`. Deterministic evaluation omits this noise.

## Continue a checkpoint

Continuing training requires the original task, variant, model scale, NOP setting, action distribution, and architecture. The example below resumes the Wall Easy run from a saved checkpoint.

```python
from swarmbots.learn import train

trainer = train(
    "SwarmBots-WallEasy-v0",
    "mappo__deepset_critic",
    load_path="runs/wall-easy/mappo/models/model_1000000_steps_final.pt",
    total_timesteps=2_000_000,
    run_dir="runs/wall-easy/mappo-continuation",
    num_envs=1024,
    device="cuda",
)
```

Final checkpoint names follow the pattern `model_<steps>_steps_final.pt`. Because collection proceeds in batches, the saved counter can exceed the requested budget by a collection batch. The path in the example must match the file saved by the training run.

`total_timesteps` specifies the target cumulative transition count. Resuming at one million transitions with a target of two million adds about one million transitions.

Loading requires the current checkpoint format and matching model settings. Checkpoints restore model parameters, counters, normalization, and optional optimizer state. Restoring the PPO optimizer requires the original scheduler and automatic learning-rate controller settings.

Three changes in `0.1.0a5` affect continuation of earlier runs.

- **Feed-forward MAT-QCX.** Earlier runs require the original code revision. Fixed scales now use two decoder blocks and narrower encoder feed-forward layers. Even at custom widths, building the actor before the critic changes the optimizer's parameter order. Recurrent MAT-QCX retains its one-block decoder and parameter order.
- **Wall tasks with climb rewards.** A new [per-unit climb flag](scenarios.md#observation-contract) adds a privileged critic input. Checkpoints trained with the previous observation layout require the original task and critic layout.
- **Discount.** The trainer retains the discount set at construction when loading a checkpoint. For compatible runs that used the previous default of `0.995`, `algorithm_kwargs={"gamma": 0.995}` restores that setting in `train` or `make_training`.

Full checkpoint loads restore SAC entropy temperature and adjustable auxiliary-loss coefficients even without optimizer state. Custom off-policy objectives also require the original per-target weights in `NextObsPredConfig`. Partial policy weight transfers retain the destination's NOP coefficients.

Off-policy learners start with an empty replay buffer after loading. If the checkpoint predates the first optimizer update, the learner uses random actions until `learning_starts`. A trained policy refills the buffer with its usual exploration strategy.

Moving averages of return and success, along with eligibility for best-model selection, persist across training calls and checkpoint continuation. The argument `learn(..., episode_return_ema_alpha=...)` sets the smoothing factor for both averages. The default is `0.01`.

If rollout warmup was incomplete at the time of the checkpoint, reconstructing the trainer requires the original `rollout_warmup_steps_per_env`.

The `.pt` checkpoint is the authoritative source for saved counters and scores. The adjacent `.pt.json` file summarizes them for inspection.

The Python API supports continuation in an existing run directory. The training example scripts require a fresh directory for each invocation. A matching variant name alone cannot establish compatibility. The architecture and observation layout must also match. The [layout versions](policy_parameters/model_scale.md) and [changelog](../CHANGELOG.md) document changes that affect compatibility.

## Evaluate a trained policy

Each evaluation uses a fresh adapter to freeze normalization statistics and manage recurrent state.

```python
from swarmbots import evaluate_policy
from swarmbots.learn import as_benchmark_policy

result = evaluate_policy(
    as_benchmark_policy(trainer, deterministic=True),
    "SwarmBots-WallEasy-v0",
    num_envs=256,
    num_episodes=256,
    seed=1000,
    device="cuda",
    action_mode="deterministic",
)
print(result.mean_return, result.success_rate)
```

The evaluation device determines where the simulation runs. The adapter transfers public observations to the actor's device, freezes observation statistics there on the first call, and returns actions to the simulator. Because the adapter shares the trained actor and preserves its training mode, evaluation should run after training or between updates.

This call evaluates one seed. A [complete benchmark report](benchmark_protocol.md) requires a fresh adapter for each seed from `1000` through `1004`. The [reporting example](api.md#five-seed-report) shows how to aggregate the five results. The `policy_metadata` field identifies the checkpoint and architecture, and `source_revision` records the benchmark commit.

### Five-seed report from a saved checkpoint

The [first training example](../examples/README.md#train-evaluate-and-record-a-preset) exits after evaluating one seed. The standalone script below runs from the source checkout root and loads the MAPPO checkpoint saved by that example. It writes `runs/first-mappo/benchmark_report.json` with results for all five protocol seeds, raw episode values, runtime metadata, and aggregate scores.

```python
import json
from pathlib import Path
import statistics
import subprocess

from swarmbots import evaluate_policy
from swarmbots.learn import as_benchmark_policy, make_training

run_dir = Path("runs/first-mappo")
checkpoint = next((run_dir / "models").glob("*_steps_final.pt"))
training_metadata = json.loads((run_dir / "run_metadata_0.json").read_text(encoding="utf-8"))
training_seed = training_metadata["training_seed"]
benchmark_id = "SwarmBots-WallEasy-v0"
source_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
trainer = make_training(benchmark_id, "mappo__deepset_critic", num_envs=2, device="cuda")
try:
    trainer.load(checkpoint, restore_optimizer_state=False)
    results = [
        evaluate_policy(
            as_benchmark_policy(trainer, deterministic=True),
            benchmark_id,
            num_envs=256,
            num_episodes=256,
            seed=seed,
            device="cuda",
            action_mode="deterministic",
            source_revision=source_revision,
            policy_metadata={
                "variant": "mappo__deepset_critic",
                "checkpoint": str(checkpoint),
                "training_seed": training_seed,
                "training_source_revision": training_metadata["source_revision"],
                "training_timesteps": trainer.n_total_timesteps,
                "settings": trainer.policy.get_hyper_parameters(),
            },
        )
        for seed in range(1000, 1005)
    ]
finally:
    trainer.env.close()

seed_returns = [result.mean_return for result in results]
seed_successes = [result.success_rate for result in results if result.success_rate is not None]
report = {
    "benchmark_id": benchmark_id,
    "seeds": [result.seed for result in results],
    "mean_return": statistics.fmean(seed_returns),
    "std_seed_mean_return": statistics.pstdev(seed_returns),
    "mean_success_rate": statistics.fmean(seed_successes) if seed_successes else None,
    "std_seed_success_rate": statistics.pstdev(seed_successes) if seed_successes else None,
    "results": [result.to_dict() for result in results],
}
output = run_dir / "benchmark_report.json"
output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(output)
```

The two-world trainer restores the policy and normalization statistics without performing any training updates. Each evaluation runs in a separate environment with 256 worlds. The report includes the training-step count restored from the checkpoint and the training seed and source revision from the original run metadata. For other checkpoints, `make_training` requires the original task, variant, model scale, NOP setting, distribution, and architecture.

The evaluation revision identifies the checkout used to run the evaluation. The training revision identifies the checkout used to produce the checkpoint. These revisions may differ if the evaluation takes place later.

## Record a checkpoint

The command below records three episodes from the Wall Easy checkpoint. The checkpoint path and policy settings must match the training run.

```bash
swarmbots record SwarmBots-WallEasy-v0 --checkpoint runs/wall-easy/mappo/models/model_1000000_steps_final.pt --variant mappo__deepset_critic --episodes 3 --output recordings/mappo
```

The Python equivalent is `swarmbots.learn.record_checkpoint(...)`. The [recording guide](recording.md) covers model scales, custom policies, and camera settings. The guide to [log plotting](log_plotting.md) explains how to plot learning curves.

## Custom training loops

`make_training` constructs the trainer without starting the learning loop. The caller controls when training runs and must close the environment afterward.

```python
from swarmbots.learn import make_training

trainer = make_training("SwarmBots-Bridge-v0", "mat_dec", num_envs=1024)
try:
    trainer.learn(
        max_total_timesteps=10_000_000,
        run_dir="runs/bridge/mat-dec",
        enable_command_prompt=False,
    )
finally:
    trainer.env.close()
```

`trainer.learn` requires one positive integer budget. The `max_total_timesteps` argument specifies an absolute target, while `additional_timesteps` specifies how many transitions to add to the current count. A rollout can carry the count past either target.

A `ScheduledEvaluationHook` evaluates the latest milestone reached by a completed rollout. After a recoverable hook failure, retrying `learn` with the same trainer, hooks, and absolute target preserves completed training updates.

The included collectors handle active-agent masks, terminal observations, and immediate autoreset. The [episode-handling guide](api.md#episode-lifecycle) and [standalone PPO example](../examples/README.md#train-without-the-included-learning-framework) cover independent learners.

## Differences from the original multi-agent methods

The SwarmBots learners adapt the original algorithms to a cooperative team objective. Three design choices affect comparisons with the original implementations.

- MAPPO and MAT, including `mat_orig`, estimate one shared team value per world instead of separate per-agent values.
- MADDPG/MATD3 use team critics. Their shared actor updates all active agents' current actions jointly through the team critic, so gradients flow through the entire joint action.
- MAT actors and critics use separate encoders by default. This includes `mat_orig`, which adapts the original autoregressive decoder. In `mat_ind__shared` and `mat_qcx__shared`, the actor and critic share a public encoder. The critic processes privileged inputs in a separate encoder.

The [references and implementation sources](references.md) identify the original formulations. The [model reference](policy_parameters/README.md) covers model dimensions, critic interactions, parameter accounting, and recurrent layouts. The [published thesis](https://resolver.obvsg.at/urn:nbn:at:at-ubl:1-108602) describes TMASAC, MAT-QCX, NOP, and signed-magnitude actions.
