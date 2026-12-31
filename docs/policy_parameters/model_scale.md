# Fixed model-scale layouts

Each scale specifies a target parameter budget for the main policy and a separate budget for next-observation prediction (NOP). The layouts in [model_scale.py](../../swarmbots/learn/presets/model_scale.py) fix hidden layer widths across tasks. The inspection tools can count parameters and fit widths to a budget, but policy construction uses the declared widths directly.

| Canonical name | Main budget | NOP budget | Base version |
| --- | ---: | ---: | --- |
| `2.5M NOP0.75M` | 2.5M | 0.75M | `2.5+0.75M-v1` |
| `5M-2L NOP1M` (default) | 5M | 1M | `5M-2L+1M-v1` |
| `5M-3L NOP1M` | 5M | 1M | `5M-3L+1M-v1` |
| `10M-3L NOP2M` | 10M | 2M | `10M-3L+2M-v1` |
| `10M-4L NOP2M` | 10M | 2M | `10M-4L+2M-v1` |
| `10M-5L NOP2M` | 10M | 2M | `10M-5L+2M-v1` |

Short names omit the NOP suffix. Setting `model_scale=None` or passing `--model-scale custom` on the command line allows explicit widths. The fixed layouts for `mat_qcx`, `mat_qcx__shared` and `mat_qcx__no_nop` use the `-v2` suffix at every scale. Earlier one-block checkpoints for these presets require the original code revision.

## Component allocation

MAT, MAPPO, SAC, TD3 and DDPG allocate approximately 40% of the base main-policy budget to the actor. The observation encoder typically accounts for 80–90% of the actor’s parameters. Feed-forward MAT-QCX narrows the encoder’s feed-forward (FF) layers to accommodate a second decoder block.

The layouts provide separate allowances for attention in one decoder block, recurrent memory, the projection of detached actor state into the critic and reception gates. The reports also list NOP and frozen target networks separately.

| Component | Common structure | Method-specific operation |
| --- | --- | --- |
| Actor observation embeddings | Same local and global multilayer perceptron (MLP) dimensions and output width | Only public inputs enter the actor. Normalization and activation settings depend on the policy family. |
| Actor encoder blocks | Same feature width, block count and local FF network with two hidden layers | Attention across robots or an additional `D -> 2D -> D` residual MLP for local actors |
| Action generation | Common encoder and output widths | Feed-forward MAT-QCX has two decoder blocks. Other token-based actors have one decoder or residual MLP block. |
| Critic observation encoder | Common feature width and block count | Attention or expanding Deep Set communication. Shared policies replace local observations with encoded public features. Q encoders also receive actions. |
| Pooled V/Q readouts | Projection, two Deep Set interactions, masked mean and two regression hidden layers | Pooled V and Q heads have the same architecture and widths. Single critics omit the second head. |
| NOP | Common projection, transition and predictor layouts within a budget | The input width of each adapter matches its source features. |

The depth label counts the blocks in each encoder. For example, a shared `2L` policy uses two public encoder blocks to select actions. To estimate value, the critic processes the resulting features through two additional private blocks. The action head, decoder and critic readout have their own depths.

At a given scale and depth, token-based methods share actor and critic feature widths. The widths of individual FF layers can vary. Decentralized encoders keep the same block count and FF widths as their attention-based counterparts. A local residual MLP replaces each attention operation and uses approximately the same number of parameters, `4D²` for feature width D. This preserves the allocation of parameters within the block while keeping each robot’s processing independent. Plain PPO uses a flattened MLP.

## Actor encoder and action-generation layouts

| Layout | Actor width D | Encoder blocks | Standard encoder FF widths | MLP head hidden width | QCX feature width | One-block QCX FF width | Original MAT FF hidden width |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2.5M | 176 | 2 | `[360,360]` | 416 | 128 | 256 | 320 |
| 5M-2L | 256 | 2 | `[512,512]` | 512 | 160 | 392 | 472 |
| 5M-3L | 212 | 3 | `[424,424]` | 616 | 160 | 432 | 512 |
| 10M-3L | 304 | 3 | `[608,608]` | 672 | 192 | 560 | 656 |
| 10M-4L | 264 | 4 | `[536,536]` | 776 | 192 | 600 | 696 |
| 10M-5L | 240 | 5 | `[472,472]` | 856 | 192 | 628 | 724 |

MAPPO, MAT-DEC and decentralized off-policy actors use the same local encoder blocks. The standard FF widths in the table also apply to MAT-IND, Original MAT and recurrent MAT. The next table gives the widths for feed-forward MAT-QCX and the private critics of the shared presets.

MAT-IND, MAT-DEC, MAPPO and independent SAC, TD3 and DDPG actors use the same per-agent [residual MLP](../../swarmbots/learn/nn_components/residual_mlp.py) head. The head computes `x = x + Linear2(GELU(Linear1(LayerNorm(x))))`. The residual stream has width D and the branch follows `D -> H -> D`. A final LayerNorm feeds the action distribution or readout. The head applies no activation after the addition and has no separate branch for context or encoder memory.

At `5M-2L`, the `256 -> 512 -> 256` block and final normalization together use 263,936 parameters before the action distribution. Custom-width policies keep their explicit MLP layouts unless the configuration specifies a `ResidualMLPConfig`.

### Shared encoders and feed-forward MAT-QCX

In `mappo__shared`, `mat_ind__shared`, `mat_qcx__shared` and `tmasac__shared`, the policy, value and NOP losses update one public observation encoder. Its parameters count once toward the actor budget. The critic receives the encoder output in place of the local observation, together with the original public global and privileged inputs. The NOP model receives public features and recorded actions.

The actor has no access to critic features. In shared MAPPO, the encoder processes each robot’s local observation and public task variables separately. Only the private training branches combine information across robots.

With the same seed and construction settings, the independent and shared versions of each method start with identical actors. The private critic adjusts its FF widths to compensate for the wider input. At `5M-2L` on PO Wall Medium, each shared version adds 288 main-policy parameters while its NOP input adapter uses 31,744 fewer parameters. Sharing therefore changes the critic inputs, the depth of the value network and the features available to the predictor, as well as which losses update the encoder.

| Layout | Feed-forward MAT-QCX encoder FF widths | FF width in each QCX decoder block | Private critic FF width for shared presets |
| --- | --- | ---: | ---: |
| 2.5M | `[232,232]` | 256 | 504 |
| 5M-2L | `[360,360]` | 400 | 702 |
| 5M-3L | `[304,304]` | 432 | 608 |
| 10M-3L | `[480,480]` | 592 | 852 |
| 10M-4L | `[428,428]` | 616 | 760 |
| 10M-5L | `[376,376]` | 632 | 684 |

At `5M-2L`, the two-block MAT-QCX decoder projects encoder queries (`256 → 160`) and actions (`A → 160`). Each block projects the concatenated context (`320 → 160`), applies causal attention to that context and cross-attention to the full 256-dimensional encoder memory, then applies a `160 → 400 → 160` FF branch. Both attention operations use four heads of width 40. Final normalization and a `160 → 256` projection with GELU precede the action readouts.

On PO Wall Medium, the actor’s 2,247,944 parameters comprise 1,308,704 for the encoder and 939,240 for action generation.

| Layout | QCX attention per block | Original MAT decoder attention |
| --- | ---: | ---: |
| 2.5M | 144,384 | 132,096 |
| 5M-2L | 236,800 | 206,080 |
| 5M-3L | 222,720 | 206,080 |
| 10M-3L | 339,456 | 296,448 |
| 10M-4L | 324,096 | 296,448 |
| 10M-5L | 314,880 | 296,448 |

The counts include attention projections and biases. For feed-forward MAT-QCX, the inspector includes both blocks in the decoder attention count and the actor total. At `5M-2L`, the two blocks contain 473,600 attention parameters. The narrower encoder accommodates the second decoder block while keeping the additional attention allowance at 236,800 parameters, equivalent to one block’s attention.

### Five-million encoder-depth comparison

The `5M-2L` actor has two encoder blocks of width 256. The `5M-3L` actor has three blocks of width 212. These dimensions apply to all token-based actors, including decentralized and off-policy actors. Critic depth also increases from two to three blocks. The NOP model and the shared architecture of plain PPO remain unchanged.

### Ten-million encoder-depth comparison

The three 10M layouts use three, four or five blocks per encoder. As depth increases, actor widths decrease from 304 to 264 to 240 and critic widths from 440 to 384 to 348. Attention and local actors use the same width and depth within each layout. Adjusting the encoder and FF widths together keeps the main-policy counts and the ratio of FF to communication parameters comparable. The NOP model has three blocks at every depth.

## Critic layouts

| Layout | Encoder width | Blocks | Encoder FF hidden width | Each V/Q readout width |
| --- | ---: | ---: | ---: | ---: |
| 2.5M | 248 | 2 | 528 | 128 |
| 5M-2L | 380 | 2 | 748 | 128 |
| 5M-3L | 316 | 3 | 632 | 128 |
| 10M-3L | 440 | 3 | 892 | 192 |
| 10M-4L | 384 | 4 | 784 | 192 |
| 10M-5L | 348 | 5 | 700 | 192 |

Pooled V and Q readouts have the same feature widths, two interaction blocks and two regression hidden layers. Within each interaction, the local hidden layer has twice the feature width D. A head of width 128 therefore uses a hidden width of 256, and a head of width 192 uses 384. Messages expand to width `5D/4`. Excluding normalization and optional gates, the local and global branches contain approximately equal numbers of parameters.

Twin critics add a second head to the shared encoder. Single V and DDPG critics keep the other components at the same size, so their totals fall by approximately the size of one Q head. Observation and action inputs can also cause small differences in encoder counts. Original MAT predicts and pools a value for each token using a value MLP sized to match one standard head. On WallEasy, critic parameter counts agree within 1% after accounting for the second Q head.

Pooled V/Q heads allow separate settings for Deep Set message width, local updates, gates and normalization. In shared critic encoders, the interaction configuration sets message width and gates. The enclosing encoder supplies LayerNorm and local FF processing. The communication module applies a residual update without repeating the normalization.

Explicit off-policy encoder and head configurations retain these controls. Fixed scales specify the standard feature widths and block counts. Low-level flattened MLP critics also keep the same width per head in single and twin configurations. When twin critics use independent encoders, each has a full copy of the encoder architecture.

## Recurrence

Recurrent MAT-IND and TMASAC add memory, temporal adapters and normalization to their feed-forward architectures. The fixed `mat_qcx__lstm` layout uses the standard MAT encoder and one decoder block. A comparison with feed-forward MAT-QCX therefore also varies encoder FF widths and decoder depth. The custom-width TMASAC configuration allows explicit MLP layouts between modules.

Recurrent MAT adds memory to both the actor and critic encoders. In the default recurrent TMASAC configuration, only the actor has memory. Its detached state supplies an additional input to the feed-forward critic. Even with the same recurrent cell type, the methods differ in where they store history and how the critic accesses it.

| Layout | MAT actor LSTM memory | TMASAC LSTM memory | TMASAC sLSTM memory |
| --- | ---: | ---: | ---: |
| 2.5M | 176 | 136 | 224 |
| 5M-2L | 208 | 168 | 264 |
| 5M-3L | 168 | 136 | 224 |
| 10M-3L | 280 | 184 | 288 |
| 10M-4L | 248 | 160 | 256 |
| 10M-5L | 216 | 144 | 232 |

TMASAC uses narrower dense LSTM memory than headwise sLSTM memory. With these widths, the two models’ main-policy parameter counts agree within 0.5% on WallEasy. Memory widths vary in multiples of eight. Temporal projections and the adapters that pass detached state to the critic match the selected memory width.

Per-layer memory settings follow encoder depth. Fixed layouts give the actor and critic the same encoder depth, while custom layouts can specify different depths.

The optional recurrent TD3 critic uses the same memory width per layer as the recurrent MAT critic. In table order, the widths are 192, 256, 208, 256, 220 and 196. Adding memory leaves the critic backbone and Q heads unchanged. Different placements of memory can add different numbers of parameters, so these comparisons measure the effects of the complete methods.

## Comparability limits

Plain PPO uses a shared MLP that processes flattened inputs. Assigning half the shared parameters to the actor and half to the critic is an accounting convention. Replacing the shared MLP with independent token encoders would change the architecture of the baseline. Original MAT also has a distinct value readout.

Several architectural differences remain at similar parameter counts. Attention and Deep Set interactions combine information across robots in different ways. A local MLP uses a similar number of parameters while processing each robot independently. Q critics receive actions in addition to observations, while V critics estimate value from the state. Recurrence and gates add parameters. Independent twin encoders duplicate the entire encoder.

Models with the same number of parameters can differ in computational cost, effective capacity and optimization. For example, autoregressive decoding, recurrent unrolls and NOP transitions reuse parameters. A controlled comparison uses the same task dimensions and structural overrides and reports component, main-policy, auxiliary and frozen-target counts separately. Setting `use_nop=False` preserves the full main-policy architecture.

## Expanding and gated Deep Set interactions

For tokens of width D, the pooled message has width M = 5D/4. The global branch normalizes its input and applies `D -> M -> activation -> masked mean -> M -> activation -> D`. The last projection is linear and has no bias. The block adds the output to the original token, then applies a separately normalized local FF residual. Shared Deep Set and transformer critic encoders use the same local FF implementation.

The expanding branch contains approximately `2DM + M² = 4.0625D²` weights, compared with `4D²` for attention. Both estimates exclude biases and normalization. Expressive power and runtime can differ at similar parameter counts.

The optional `maddpg__gated_deepset_critic`, `matd3__gated_deepset_critic` and `masac__gated_deepset_critic` presets add feature-wise reception gates to the critic encoder. All other dimensions remain unchanged, so the gates increase the parameter count. The private Q heads use the same ungated Deep Set interactions as the corresponding standard presets.

Each gate receives the normalized local token and the processed global message. A hidden layer of width D/4 and sigmoid outputs determine how much of each of the M message features reaches the receiver before compression. All receivers use the same pooled message. A gate can therefore weight its features but cannot select individual senders.

`deepset_interaction_config` specifies `message_dim`, local `hidden_dims`, `gated`, `gate_hidden_dim` and `gate_input_dim_cap`. By default, `gate_input_dim_cap` is `None` and the gate receives all features. A positive cap selects the first `min(D, cap)` local features and the first `min(M, cap)` features of the processed global message.

The output still covers all M message features. Changing the cap leaves `gate_hidden_dim` and the other components unchanged. Excluding biases, a gate of hidden width H uses `H * (min(D, cap) + min(M, cap) + M)` weights with a cap and `H * (D + 2M)` weights with full inputs.

For example, `policy_kwargs={"deepset_interaction_config": {"gated": True, "gate_input_dim_cap": 256, "gate_hidden_dim": 128}}` sets the input cap and hidden width independently.

In off-policy Deep Set presets, `gated` controls the encoder. The separate `critic_deepset_head_gating` option defaults to `False`. Setting `policy_kwargs={"critic_deepset_head_gating": True}` enables gates in the Q heads with either a gated or an ungated encoder. The head gates use the same cap and hidden-width overrides. Fixed-scale configurations record the resolved message and gate dimensions for both the encoder and the heads. Explicit low-level configurations can override these defaults.

## Common NOP core

| Component | 2.5M | 5M-2L / 5M-3L | 10M-3L / 10M-4L / 10M-5L |
| --- | --- | --- | --- |
| Latent / transition width | 128 | 192 | 256 |
| Transition FF hidden widths | `[512]` | `[384]` | `[384]` |
| Transition blocks / heads | 2 / 4 | 2 / 4 | 3 / 4 |
| Source bridge hidden widths | `[256,256]` | `[256,256]` | `[320,320]` |
| Predictor hidden widths | `[192,192]` | `[192,192]` | `[256,256]` |

All three 10M layouts use the same three-block NOP model, regardless of policy encoder depth. Each residual block combines attention with an FF network. The latent features and attention have width 256, and the FF network has one hidden layer of width 384 (`256 → 384 → 256`). This gives the auxiliary model approximately 2M parameters.

Both NOP wrappers use `transition_model_num_feedforward_hidden_layers` to set the number of hidden layers in each transition MLP. The transition model records this setting as `num_feedforward_hidden_layers` in its metadata.

With separate encoders, MAT, MAPPO and the off-policy presets predict future observations from critic features. Shared MAPPO, shared MAT, shared TMASAC and plain PPO use the shared encoder. Only the input to the source adapter depends on the width of the policy encoder. Task-specific action and target dimensions affect the input and output matrices while the hidden widths stay fixed.

Regular TMASAC predicts from critic features that already encode the first replay action. Its predictor skips the first transition. In `tmasac__shared`, prediction starts from public features before the action enters the critic. The predictor therefore applies every recorded action, including the first.

Setting `use_nop=False` leaves the main-policy dimensions unchanged. Enabling NOP for both actor and critic creates two full auxiliary models, each with its own parameter budget.

## Registry, counts and checkpoints

`list_variants()` lists the core presets. `list_variants(include_hidden=True)` also lists two NOP controls (`mat_qcx__no_nop`, `tmasac__no_nop`) and the three gated Deep Set presets. The [available-variant reference](../learning.md#select-a-variant-and-task) describes the baseline families.

Preset modifiers follow a double underscore, as in `mat_qcx__lstm` and `matd3__deepset_critic`. Training, recording, and inspection accept the same names.

Checkpoints record the resolved actor and critic configurations and the layout version. Loading requires the current checkpoint format and a matching task, distribution, NOP configuration, architecture and observation layout. Resuming an earlier feed-forward MAT-QCX run requires its original code revision. Initializing the full actor before the critic changes optimizer parameter order even with custom widths.

The [inspector](README.md) and [diagram generator](diagrams/README.md) measure each policy’s parameter count. Even with fixed hidden widths, counts can vary with observation and action dimensions and the number of padded agent slots. Flattened PPO is particularly sensitive to these dimensions. The commands below generate a report for one scale and the full gallery of current core presets.

```bash
swarmbots-inspect-policies --model-scale 5M-2L --output-dir docs/policy_parameters/generated/5M-2L
swarmbots-diagram-policies
```

## Experimental comparisons

The table identifies which components stay fixed and which change in each comparison. Unless specified otherwise, the comparisons use the same learner, action distribution, NOP settings and task dimensions. The controls assume fixed scales and common structural settings. Custom widths (`model_scale=None`) can also change the encoder and head architectures, so those comparisons require a separate check of each component.

| Comparison | Controlled components | Intended difference |
| --- | --- | --- |
| `mat_ind` / `mat_dec` | Critic, action head, actor FF layout and training defaults | Actor attention versus matched local MLP processing |
| `mat_dec` / `mappo__deepset_critic` | Local actor structure and V readout | Attention versus Deep Set critic communication |
| `tmasac` / `tmasac_dec` and `tmatd3` / `tmatd3_dec` | Critic, actor and head budgets, and learner settings | Actor communication |
| `tmasac_dec` / `masac__deepset_critic` and `tmatd3_dec` / `matd3__deepset_critic` | Local actor and private Q heads | Critic communication |
| `mat_ind` / `mat_qcx` | Encoder feature width and depth, critic, distribution and learner settings | Autoregressive conditioning, narrower encoder FF layers and additional attention capacity |
| Each `__shared` preset / its independent counterpart | Actor architecture and initial weights, nominal main budget and learner settings | Shared representation, private critic inputs and FF widths, auxiliary gradient paths and, for TMASAC, actor update timing |
| Ordinary / gated Deep Set presets | Backbone widths/depth, actor and private heads | Additional reception gates and their parameters |
| NOP enabled / disabled within one variant | Complete main-policy architecture | Auxiliary objective and its encoder gradients |

A direct comparison of `mat_ind` with `mappo__deepset_critic` changes communication in both the actor and the critic. The `mat_dec` control separates these effects. With the same fixed scale, seed and settings, `mat_dec` and `mappo__deepset_critic` start with identical actor encoders, action heads and distribution weights.

TMASAC and TMATD3 use centralized actors with attention. Comparing each method with its decentralized `*_dec` variant isolates communication in the actor. Comparing that variant with its Deep Set counterpart isolates communication in the critic.

With the same seeds and settings, `tmasac_dec` starts with the same actor weights as `masac__deepset_critic`. The initial actor weights also match for `tmatd3_dec` and `matd3__deepset_critic`, including their target actors.

Feature layers share initialization gains, with smaller gains for action and value outputs. Attention uses Xavier initialization. Matching gains can still produce different feature variances across architectures. High-level PPO components use a common base learning rate unless `algorithm_kwargs["parameter_lr_multipliers"]` specifies multipliers for individual components.

Independent MLP heads and QCX both normalize inputs before residual processing. QCX also applies a projection and activation after its final decoder normalization. It normalizes learned context tokens by default, as controlled by `MATNormalizationConfig.normalize_context_tokens`. Original MAT uses a post-normalized decoder and a token-wise V readout. Because these differences affect both feature variance and gradient paths, comparisons with Original MAT measure the complete baseline.

Plain PPO changes both the architecture and the objective. Its flattened backbone changes which parameters the actor and critic share and where NOP gradients flow. PPO computes the likelihood ratio and KL divergence for the joint action, whereas MAT and MAPPO clip ratios per agent. Even with identical clipping ranges and KL targets, the effective trust regions and signals for learning-rate adaptation can differ.

Cross-learner comparisons also measure complete methods. PPO, SAC, TD3 and DDPG differ in their objectives, policy distributions, use of on-policy data or replay, and optimizer schedules.

At a fixed budget, deeper encoders use narrower actor and critic features. The repeated blocks keep similar ratios of FF to communication parameters, and the action head uses wider hidden layers to compensate for the narrower actor. A depth comparison therefore varies width as well as block count. The QCX decoder requires fewer attention parameters at smaller actor widths because its memory projections receive encoder features. Original MAT keeps the same decoder attention budget within each tier.

In recurrent off-policy presets, the projection of detached actor state adds both parameters and information to the critic. A comparison with the feed-forward version therefore changes the critic’s inputs as well as the actor’s memory.

Parameter matching also leaves differences in computation and data reuse. Feed-forward replay samples individual transitions, while recurrent replay samples sequences. Before masking, a recurrent batch has `batch_size × learning_steps` positions that contribute to learning. Burn-in positions require computation but contribute no scored losses.

After learning begins, `replay_exposure` controls the average number of times a collected transition contributes to a replay loss. Each cycle performs `replay_exposure × collected_transitions / learning_positions_per_batch` updates. The result must be a positive integer. The trainer rejects incompatible settings before allocating environments and carries no fractional updates between cycles.

The default off-policy batch budget is 1,024 learning positions, independent of the number of environments and the rollout length. Feed-forward learners sample 1,024 transitions. Recurrent learners use `ceil(1024 / learning_steps)` complete sequences after applying any override to the learning horizon. The default horizon of 64 steps gives 16 sequences. If the horizon does not divide 1,024 evenly, rounding adds less than one sequence. Horizons above 1,024 still require one complete sequence.

The registered feed-forward and recurrent off-policy presets use `replay_exposure=8.0`. With the default batch and a one-step rollout, 1,024 environments yield eight updates per cycle and 2,048 yield sixteen. The default of 1,024 environments supports parallel execution on CUDA. For smaller workloads that yield fractional updates, one option is to increase the number of environments to 1,024 while keeping the default batch size and learning horizon.

An explicit `algorithm_kwargs["batch_size"]` counts transitions for feed-forward learners and sequences for recurrent learners. Changing `replay_exposure` changes data reuse. Batch size and `rollout_steps_per_iteration` determine how the trainer groups those uses into updates. Any change to parallelism, batch size or recurrent horizon must preserve an integer update count. At equal exposure, update timing, temporal correlations, state reconstruction and batch composition can still differ.

Off-policy presets share the optimization, replay and NOP defaults in the [training reference](../learning.md#customize-training). TD3 delays actor and target updates and smooths target actions. DDPG uses a single critic without delay or smoothing. The two methods can therefore update their targets at different frequencies even with equal target mixing coefficients.

With the default 1,024 environments, feed-forward learners switch from random exploration to the policy once replay contains at least 10,000 transitions. Recurrent presets collect random actions for at least one full burn-in and learning sequence per environment. The default 96 vector steps cover 98,304 transitions.

Collection proceeds in rollout batches, and recurrent updates require a segment with a stored initial state. A controlled comparison sets the same explicit `learning_starts` for both methods and records when the first update occurs and how many updates each method performs.

For recurrent MAT, the default four-step on-policy rollout also sets the sequence length for truncated backpropagation through time (TBPTT). Hidden state persists across rollouts, but gradients propagate only through the current rollout. There is no separate burn-in stage. Evaluating longer memory horizons requires an explicit choice of rollout length because the default limits gradient propagation to four steps.

Even at the same three-step NOP horizon, the number of prediction targets can vary. Before episode boundaries shorten the windows, a four-step PPO rollout contains `4 + 3 + 2 = 9` valid future targets. Longer PPO rollouts reduce truncation at rollout boundaries. Recurrent replay scores complete prediction windows within the learning segment. When critic features already include the executed action, NOP skips the first transition of its auxiliary model.

A controlled NOP comparison keeps the learner and rollout or replay protocol fixed. When protocols differ, a comparison report includes the number of scored prediction origins and future targets alongside the horizon.

Measured counts also help interpret nominal budgets. On WallEasy, the smallest NOP model uses approximately 0.67–0.69M parameters against its nominal 0.75M allowance. Because hidden widths stay fixed across tasks, the measured count for each task accompanies its budget label.

Variation across independent training runs estimates uncertainty due to training. Repeated evaluation with different seeds measures variation for a given trained policy. A complete report distinguishes training seeds from evaluation seeds and includes resolved hyperparameters, model-scale versions, source provenance, measured main-policy and NOP counts, temporal horizons, replay exposure and first-update timing.

Before the first update, training metadata records the construction seed and options, the resolved environment settings, the Git commit and a hash of any uncommitted source changes. The experiment report supplies the evaluation seeds, measured exposure and actual first-update timing.
