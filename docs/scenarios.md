# Scenario catalog

The 18 registered SwarmBots tasks cover coordinated locomotion, physical reconfiguration, partial observability, and payload transport. Eight of these tasks form the core evaluation suite. All tasks use the same articulated modular units and the same interface for actuators and connectors. Policies control both the movement of the units and the connections between them.

| Wall traversal | Finding an opening |
| --- | --- |
| ![Wall traversal rollout](assets/wall.gif) | ![Opening exploration rollout](assets/find-opening.gif) |

These examples illustrate swarm behavior during a rollout. They do not constitute canonical evaluations.

## Scenario maturity and versioning

SwarmBots is an **alpha benchmark**. Each scenario also has a maturity label indicating how thoroughly its design has been tested.

**The easy, medium, and hard variants of both fixed-wall and PO-wall tasks are in beta, as is FindOpening. All other registered scenarios are in alpha.**

| Maturity | Meaning |
| --- | --- |
| **Alpha** | Limited task-level testing. Difficulty may be too high or too low, reward functions may encourage unintended behavior, and success conditions or other task details may need revision. |
| **Beta** | Extensive internal testing, with no feedback from other researchers to date. Further testing may reveal limitations that warrant changes to the task design. |
| **Stable** | Reserved for a future stage after broader validation and independent research feedback. No scenario currently has this status. |

Maturity labels describe confidence in the registered task design. They convey no information about difficulty, policy performance, or membership in the core suite. Custom variants require separate validation. The benchmark remains in alpha even when individual scenarios reach beta.

Feedback can be submitted through [GitHub issues](https://github.com/brn-dev/swarmbots/issues) or by email to Dominik Baron at [dominik.b4ron@gmail.com](mailto:dominik.b4ron@gmail.com). Reports are most useful when they include the task ID, package version or Git commit, configuration, seed, and observed behavior.

The maturity label and the three version identifiers describe different aspects of an experiment.

- **Scenario maturity** (`alpha`, `beta`, or eventually `stable`) records the current testing assessment. It is available as `BenchmarkSpec.maturity`, in `swarmbots list` / `describe`, and as `metadata.benchmark_maturity` in evaluation reports.
- **Task version** (the `-v0` suffix in a benchmark ID) identifies the registered task definition. A maturity promotion alone does not change the ID. Changes to rewards, observations, success or termination conditions, morphology distributions, or physics that make scores incomparable should use a new task version.
- **Package version** (such as `0.1.0a5`) identifies the implementation release. For development checkouts, the package version and Git commit together identify the implementation used.
- **Protocol version** (currently `0.1`) identifies the evaluation and reporting procedure, independently of task maturity.

## Registered tasks

| Benchmark ID | Task | Maturity | Core suite | Terminal success metric |
| --- | --- | --- | --- | --- |
| `SwarmBots-WallEasy-v0` | fixed 0.2 m wall | Beta | no | yes |
| `SwarmBots-WallMedium-v0` | fixed 0.3 m wall | Beta | yes | yes |
| `SwarmBots-WallHard-v0` | fixed 0.4 m wall | Beta | no | yes |
| `SwarmBots-WallMixed-v0` | 0.3 m or 0.4 m wall, equally likely per episode | Alpha | no | yes |
| `SwarmBots-POWallEasy-v0` | connected locomotion over a hidden 0.25 m wall | Beta | no | yes |
| `SwarmBots-POWallMedium-v0` | connected locomotion over a hidden 0.3 m wall | Beta | yes | yes |
| `SwarmBots-POWallHard-v0` | connected locomotion over a hidden 0.4 m wall | Beta | no | yes |
| `SwarmBots-FindOpening-v0` | exploration within an episode to find a hidden opening | Beta | yes | yes |
| `SwarmBots-Bridge-v0` | narrow movable bridge traversal | Alpha | yes | yes |
| `SwarmBots-Climb-v0` | platform climbing | Alpha | yes | yes |
| `SwarmBots-VerticalReach-v0` | elevated goal reaching | Alpha | yes | yes |
| `SwarmBots-PayloadPlane-v0` | single-payload transport | Alpha | no | no; report return |
| `SwarmBots-PayloadStep-v0` | payload transport over a step | Alpha | yes | yes |
| `SwarmBots-DualPayloadPlane-v0` | two-payload transport | Alpha | no | no; report return |
| `SwarmBots-PayloadGoal-v0` | single-payload delivery to a sampled goal | Alpha | no | yes |
| `SwarmBots-PayloadGoalSequence-v0` | single-payload delivery through three ordered goals | Alpha | no | yes |
| `SwarmBots-MultiPayloadGoal-v0` | variable payload-to-goal assignment | Alpha | yes | yes |
| `SwarmBots-MoveToGoal-v0` | sampled-goal navigation | Alpha | no | no; report return |

In the Wall and PO-wall tasks, connected units must coordinate their movements to cross an obstacle. The fixed-wall variants use heights of 0.2, 0.3, and 0.4 m. The partially observable PO-wall variants add randomized geometry that the actor cannot observe directly. Their wall heights are 0.25, 0.3, and 0.4 m. The hard PO-wall task raises the wall while retaining the medium variant's observations, rewards, and randomization.

After settling, some units may already be beyond the wall. The reset distribution deliberately includes these partially solved configurations, which provide an implicit curriculum without changing the distribution over training. The environment marks climb and pass milestones already reached at reset and awards no retroactive rewards. Success still requires every active unit to reach the finish threshold.

In `SwarmBots-WallMixed-v0`, each world samples a wall height at reset. That height determines the collision geometry, height-dependent rewards, and the actor's height observation throughout the episode. Separate evaluations at each height use `scenario_kwargs={"wall_height_options": [0.3]}` and `scenario_kwargs={"wall_height_options": [0.4]}`. Both retain the single scalar observation used in mixed-height training, so the same policy can run in either evaluation.

FindOpening also tests behavior under partial observability. The swarm must locate a hidden passage using observations gathered within the episode and coordinate its movement through the opening.

In Bridge, the swarm crosses a narrow, movable support. Climb requires every active unit to reach a platform goal. In VerticalReach, a single unit entering the elevated goal volume suffices for success. The payload tasks extend coordination to the transport of external objects, including multiple payloads with individual goals.

`swarmbots.CORE_BENCHMARK_IDS` and `swarmbots.ALL_BENCHMARK_IDS` list the core and full suites, respectively. The [benchmark protocol](benchmark_protocol.md) defines the evaluation procedure. Because reward scales vary across tasks, return comparisons are meaningful only within a task.

## Robot and assembly

The default unit has four articulated limbs, eight hinges, and four connectors. Continuous actuator actions control its movement. Connector actions request connections or disconnections. Because connections carry physical loads, changes to the connection graph alter the mechanics of the swarm during an episode.

The connectors sit on the outer surfaces of the rounded limb caps. The distance between connectors determines the initial spacing of the assembled units.

All registered scenarios allocate five agent slots. At reset, the environment samples an assembly of four or five active units from the shared [morphology population](benchmark_protocol.md#morphology-population). `agent_mask` distinguishes active units from unused slots. Canonical evaluation draws from this same population and does not test unseen morphologies.

The lowest surface of the initial assembly starts 1 mm above the floor. The assembly settles under simulated physics before the episode begins. Settling consumes no control steps and contributes nothing to episode return.

Scenario constructors accept keyword overrides through `make_scenario(..., **scenario_kwargs)` or `make_env(..., scenario_kwargs={...})`. The [customization example](#scenario-customization) illustrates a modified task.

## Observation contract

`local_obs` contains proprioception, connection state, and optional connector positions for every agent. `global_obs` contains shared task features that the actor is allowed to observe. `agent_mask` distinguishes active units from padding.

The privileged fields `hidden_local_vars` and `hidden_global_vars` support centralized critics, auxiliary losses, and diagnostics. Using either field as an actor input invalidates a benchmark result. The official evaluator removes both keys before calling a policy.

`hidden_global_vars[..., 0]` is the unnormalized active-agent count, equal to the sum of `agent_mask`. Scenario-specific privileged global fields follow from index 1.

For each unit in a wall task, `hidden_local_vars` contains one binary flag per pass threshold, in the order specified by `wall_pass_thresholds`. When climb rewards are enabled, a final flag records whether the unit has crossed the wall centre (`y > wall_y`) and can no longer earn climb rewards. The flag also covers units that start beyond the wall. It stays set if the unit falls back and resets at the next episode. For example, PO Wall Medium has two pass flags followed by the climb flag.

For the default robot with four limbs and eight hinges, each agent's `local_obs` contains 71 float32 features. The table gives their order in Python slice notation.

| Slice | Meaning |
| --- | --- |
| `0:3` | Root position `(x, y, z)` in world coordinates, metres |
| `3:9` | Root orientation: first two rotation-matrix columns, each in `(x, y, z)` order |
| `9:25` | Eight hinge angles as interleaved `(sin(angle), cos(angle))` pairs |
| `25:39` | MuJoCo generalized velocity order: root linear velocity (m/s), root angular velocity (rad/s), then hinge velocities (rad/s) |
| `39:59` | Four connector records: `(disconnected, connected, sin(twist), cos(twist), disconnect_potential)` |
| `59:71` | Four connector positions in world coordinates, metres, flattened `(x, y, z)` |

Both the sine and cosine of the twist angle are zero when no valid connection exists. Disconnect potential records accumulated control input and does not represent a physical measurement. `agent_mask` identifies inactive slots. Custom joint or observation settings change the offsets in the table. Actions follow the hinge and connector order used in the observations.

The contents of `global_obs` depend on the task. Unless stated otherwise, positions use world coordinates.

| Task | Shared features |
| --- | --- |
| WallEasy, WallMedium, WallHard, PO Wall, Bridge | Empty; privileged obstacle information is not actor input |
| WallMixed | Wall height above ground, in metres |
| FindOpening | Empty; privileged opening information is not actor input |
| Climb, VerticalReach | Goal position `(x, y, z)` |
| MoveToGoal | Goal position `(x, y)` |
| PayloadPlane, PayloadStep | Payload position `(x, y, z)`, followed by its six-dimensional orientation |
| DualPayloadPlane | Two consecutive payload position/orientation records |
| PayloadGoal, MultiPayloadGoal | One 12-feature record per payload slot: active flag, position (3), orientation (6), goal `(x, y)`; PayloadGoal has exactly one active slot |
| PayloadGoalSequence | Payload/current-goal record (12), full route coordinates (6), active-goal one-hot (3), and hold completion fraction (1): 22 features by default |

PayloadGoalSequence can append the following features in the order shown. All options default to `False`. Enabling all three increases the number of public features to 27.

| Option | Appended features |
| --- | --- |
| `include_goal_delta_obs` | World-frame XY displacement `current_goal_xy - payload_xy` (2) |
| `include_payload_velocity_obs` | Payload world-frame linear XY velocity in m/s (2) |
| `include_goal_inside_obs` | Binary inside-current-goal flag (1) |

Normalization and next-observation prediction (NOP) apply to the vectors. The inside flag and the one-hot stage indicator retain their raw values.

For inactive MultiPayloadGoal slots, the position and goal coordinates are zero and the orientation is the identity. The payload masks are independent of `agent_mask`. The spaces `env.single_observation_space` and `env.single_action_space` describe one world for the selected task. The corresponding spaces without `single_` also include the world dimension.

## Success and termination

The success metric is a single boolean for the team and excludes inactive slots. For tasks that define success, `info["success"]` refers to the episode that produced the current step, including the terminal step. Under `NEXT_STEP` autoreset, reset-only entries have zero reward and a false success flag. These entries do not contribute to episode statistics or learning transitions.

| Task | Success condition |
| --- | --- |
| Wall and PO Wall | Every active unit has `y > wall_y + wall_success_threshold` |
| FindOpening | Every active unit has `y > wall_y + opening_y_margin` |
| Bridge | Every active unit has `y > success_y` and its root at or above the destination platform top (`z >= 0`), with no active unit below `fall_z_threshold` |
| Climb | Every active unit's root lies within `goal_radius` of the 3D goal |
| VerticalReach | At least one active unit's root lies inside the goal box |
| PayloadStep | Payload centre reaches `payload_success_y` and the required height while remaining over the step's finite width and length |
| PayloadGoal | The single payload centre lies within `goal_radius` of its 3D goal (goal height is the payload radius) |
| PayloadGoalSequence | The payload completes all three goals in order, staying within each goal's 0.15 m 3D centre tolerance for at least 0.5 s of consecutive observed control intervals |
| MultiPayloadGoal | Every active payload centre lies within `goal_radius` of its assigned 3D goal (goal height is the payload radius) |

PayloadPlane, DualPayloadPlane, and MoveToGoal use episode return as their score and have no success metric. On tasks that define success, meeting the success condition ends the episode. A fall in Bridge or a nonfinite simulator state can also end an episode in failure.

The default control period is `0.003 * 10 = 0.03` seconds. By default, the environment truncates an unfinished episode after 500 control steps, or 1,000 for PayloadGoalSequence. The field `info["reward_terms"]` lists the reward components. Their weights and thresholds appear in `env.get_settings()` and the exported evaluation metadata.

Some wall tasks award extra forward progress as a unit approaches the wall and clears the top. This boost increases gradually over a vertical distance of one body radius. Once the unit crosses the far face of the wall, it retains the accumulated progress as it descends. Reward calculations at reset and at each step use the same potential and the wall height for that episode.

By default, connection topology affects the swarm's physical behavior but carries no direct reward or penalty. The [changelog](../CHANGELOG.md) records changes to rewards and physics that can make scores from different revisions incomparable.

### Wall isolation penalty and connectivity

Wall, PO Wall and WallMixed support an optional isolation penalty. At each control step, the team reward includes the signed weight `units_without_connections_reward_weight` multiplied by the fraction of active robots with no connected partner. The default weight is zero. With a weight of −0.003 and two of five robots isolated, the contribution is −0.0012. This term appears in `info["reward_terms"]["isolation"]` and is independent of `progress_reward_weight`.

The [isolation study](https://results.swarmbots.dev/#isolation) uses training weights of 0, −0.0015, −0.003 and −0.005. For example, the −0.003 condition uses `scenario_kwargs={"units_without_connections_reward_weight": -0.003}` for training and `scenario_kwargs={"units_without_connections_reward_weight": 0.0}` for evaluation. Both deterministic and stochastic evaluations exclude the penalty.

The following diagnostics appear in `info` even when the weight is zero. They do not enter the policy observations.

| Field | Meaning |
|---|---|
| `connected_steps` | Sum over stable control steps of the fraction of active robots with at least one partner. Two disconnected pairs contribute 1 per step, as does a single connected group of four. |
| `spawn_across` | At least one active robot started beyond the wall centre after reset and any settling. |
| `success_from_across` | The episode succeeded and `spawn_across` was true. |
| `new_pass` | At least one robot that started at or before the wall centre has passed a milestone at or beyond the centre. The flag stays set after backtracking. |

The learner records these fields at episode end with the prefix `ep_task_`. The study computes connectivity over a training interval by dividing the sum of `connected_steps` by the sum of episode lengths for the same completed episodes.

## Payload delivery tasks

### PayloadGoal

In PayloadGoal, the swarm must move the centre of one box to within 0.35 m of a goal. The payload starts one metre ahead of the swarm. Both share a random XY translation within ±0.25 m.

The environment samples the goal before physics settling and keeps it fixed throughout the episode. By default, it samples a point on an arc of radius 3 m spanning 120° about the world +Y direction. It then adds independent, unbounded Gaussian noise with a standard deviation of 0.15 m to each XY coordinate. Settling can shift the payload relative to this arc.

`goal_arc_radius`, `goal_arc_degrees`, and `goal_noise_std` configure the goal distribution. An approach reward encourages the swarm to gather near a reference point behind the payload. The [approach options](#approach-reward-options) apply to both single-payload delivery tasks.

### PayloadGoalSequence

In PayloadGoalSequence, the swarm must deliver a single payload to three goals in order within 1,000 control steps (30 s). At reset, the environment samples the full route and rotates it together with the starting assembly by a uniformly sampled yaw angle. The route remains fixed throughout settling and the episode.

| Leg | Uniform distance | Uniform turn relative to the preceding direction |
| --- | --- | --- |
| First | 0.9–1.1 m | ±5° from the starting forward direction |
| Second | 1–2 m | ±45° |
| Third | 1–2 m | ±90° |

`goal_distance_ranges` and `goal_turn_arc_degrees` specify corresponding sequences of distances and turns. In a custom route, the minimum length of each leg must exceed twice `goal_radius`.

A delivery counts when the payload centre remains within 0.15 m of `(goal_x, goal_y, payload_radius)` for `goal_hold_time=0.5` s. At the default 30 ms control period, 18 consecutive observations inside the goal confirm 17 intervals spanning 0.51 s. The public hold fraction divides the number of consecutive observations inside the goal by 18. It does not measure elapsed time directly.

Leaving the goal resets the hold. Reaching a later goal before its turn has no effect. Each intermediate delivery changes the target without resetting the scene. Only the final delivery ends the episode in success.

Forward and approach rewards follow the current goal, with default weights of 10 and 1, respectively. Changing targets introduces no jump in the shaping rewards. Each intermediate delivery earns `waypoint_reward=2`, and the final delivery earns `success_reward=5`.

After the final delivery, the goal coordinates retain the final point, the one-hot stage indicator becomes zero, and the hold fraction is 1. The optional inside-goal flag indicates whether the payload is inside the target shown in the current observation. The flag alone does not establish that the hold is complete.

`info["goals_completed"]` and `goal_<n>_reached` record partial progress. The zero-based `current_goal_index` equals `num_goals` when the route is complete. The included learners log episode means as `ep_task_goals_completed` and `ep_task_goal_<n>_reached`, including episodes that time out. Evaluation with a frozen policy adds the prefix `eval_stochastic_` or `eval_deterministic_` and averages each metric over the episodes that report it.

By default, the entire bonus for a goal is paid on completion. The option `goal_hold_reward_fraction` assigns a fraction `f` of each bonus `B` to the hold period (default `0`). The hold reward is `f * B * (h_next - h_previous)`, where `h` is the fraction of required hold intervals confirmed. Completion pays `(1 - f) * B`. The environment scales both amounts by `progress_reward_weight`.

The first observation inside a goal confirms no interval and earns no hold credit. Leaving the goal reverses accumulated credit. A timeout can retain partial credit without counting as a completed delivery. Comparisons should report the hold reward fraction because it changes the timing of rewards and the discounted return.

### Approach reward options

The reference point for pushing lies one payload radius behind the payload, along the line from the current goal to the payload. Its coordinates are `payload_xy - payload_radius * unit(goal_xy - payload_xy)`. For each active unit, the default zone potential considers the distance of its root beyond a radius of 1.25 m around this point. The potential is the negative mean of these distances. This encourages the swarm to approach from behind while allowing it to push in other directions.

With `towards_payload_potential="pseudo_huber"`, the potential is `-mean(sqrt(d_i**2 + s**2) - s)` over all active roots. Here, `d_i` is the horizontal distance to the reference point and `s` is `towards_payload_softness` (default 0.5 m). The potential varies approximately linearly at large distances and quadratically near the reference point, with no flat zone. `towards_payload_goal_radius` applies only in the default `"zone"` mode.

Both modes reward changes in potential according to `progress_reward_weight`, `towards_payload_reward_weight` (default 1), and `potential_reward_discount_factor`. If the potential discount is 1, stationary geometry earns zero reward from this term. Setting `towards_payload_reward_weight=0.0` disables approach shaping for an ablation. The resolved settings record overrides supplied through `scenario_kwargs`.

### Multiple payloads and placement

MultiPayloadGoal samples goals from a rectangle and omits the approach reward. Its assignments allow all active payloads to occupy their goals simultaneously without overlap in their reset orientations. `goal_rect` bounds the payload centres. Custom rectangles must accommodate the maximum number of active payloads.

At reset, payload spacing depends on shape and radius. `payload_spawn_margin` specifies the requested minimum spacing between centres. The resolved `payload_spawn_spacing` may be larger to prevent overlap. DualPayloadPlane increases the default X offsets for larger shapes. Explicit `payload_offset_x` placements must provide sufficient clearance.

In PayloadStep, climb shaping applies within the platform width. To reach the climb milestone, the payload centre must be at the required height and over the finite platform.

## Action contract

The `actuators` field takes continuous values in `[-1, 1]`. The `connectors` field also uses continuous values by default. A positive value immediately requests a connection when an eligible partner is nearby. Negative values increase the accumulated disconnection intent according to their magnitude. Positive values reduce it, and zero leaves it unchanged.

Setting `continuous_connector_actions=False` allows ablation studies. Results under this setting are not directly comparable to those from the registered defaults.

## Scenario customization

The following example creates a custom variant of PO Wall Medium with a 0.35 m wall and discrete connector actions.

```python
from swarmbots import make_env

env = make_env(
    "SwarmBots-POWallMedium-v0",
    num_envs=128,
    device="cuda",
    scenario_kwargs={
        "wall_height": 0.35,
        "continuous_connector_actions": False,
    },
)
env.close()
```

Reports for a custom variant must identify the base task and list every override so that the results remain distinct from those for the registered configuration.

The constructor validates custom geometry and reset settings. Climb, PayloadGoal, PayloadGoalSequence, and MultiPayloadGoal require a finite `goal_radius >= 1e-6` metres. Reset settling requires a finite `reset_settle_timestep_scale > 0`. Invalid sampling distributions or goal regions raise errors during construction.
