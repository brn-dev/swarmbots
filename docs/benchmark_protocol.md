# Benchmark protocol 0.1

Protocol 0.1 defines how to compare policies on registered SwarmBots tasks. It specifies the task settings, evaluation episodes, permitted actor inputs, and reporting requirements. Each study selects and reports its own training algorithms and budgets.

**SwarmBots is an alpha benchmark.** The protocol supports comparisons between runs that use the same documented implementation. Following the protocol does not establish that each task's difficulty, rewards, or success conditions have been validated. The [scenario maturity labels](scenarios.md#scenario-maturity-and-versioning) describe the extent of testing for each task. The core suite includes both alpha and beta scenarios to cover a range of tasks.

## Core suite

`swarmbots.CORE_BENCHMARK_IDS` lists the eight tasks in the core suite.

| Benchmark ID | Challenge |
| --- | --- |
| `SwarmBots-WallMedium-v0` | Fixed 0.3 m wall traversal |
| `SwarmBots-POWallMedium-v0` | Connected locomotion over a hidden 0.3 m wall, with partial observability adding difficulty |
| `SwarmBots-Bridge-v0` | Narrow movable bridge traversal |
| `SwarmBots-FindOpening-v0` | Exploration within an episode to locate a hidden opening |
| `SwarmBots-Climb-v0` | Platform climbing |
| `SwarmBots-VerticalReach-v0` | Elevated goal reaching |
| `SwarmBots-PayloadStep-v0` | Payload transport over a step |
| `SwarmBots-MultiPayloadGoal-v0` | Multiple payloads delivered to assigned goals |

`swarmbots.ALL_BENCHMARK_IDS` lists all 18 registered tasks. The [scenario catalog](scenarios.md) describes each task and its success conditions. Scores are reported separately for each task. Because reward scales vary by task, the unnormalized average return across the suite has no meaningful interpretation.

## Evaluation

The same procedure applies to each task and checkpoint.

1. Use the unmodified registered scenario and its episode limit of 500 control steps, or 1,000 for PayloadGoalSequence. `get_benchmark_spec(id).episode_length` returns this limit.
2. Evaluate the policy with seeds `1000`, `1001`, `1002`, `1003`, and `1004`.
3. For each seed, run 256 parallel worlds and include only the first episode from each world.
4. Use deterministic policy actions unless the experiment specifically studies stochastic evaluation.
5. Report mean episode return for every task and the success rate for each task that defines success in the registry.
6. For each metric, report the mean and population standard deviation across the five seed-level means. Include all raw per-episode values.

Each task therefore contributes 1,280 evaluation episodes per checkpoint. Counting one episode per world keeps the sampled population consistent across policies, even when some policies finish episodes and trigger autoresets earlier than others.

Every episode begins after the scenario's default physics settling. This applies to explicit resets and autoresets alike. Settling consumes no control steps and contributes nothing to episode return. A pre-release implementation applied settling only to autoresets. Results from that implementation require a new evaluation under protocol 0.1.

By default, one call to the evaluator runs 256 worlds with a single seed.

```python
from swarmbots import evaluate_policy

result = evaluate_policy(
    policy, benchmark_id, seed=1000, num_envs=256, num_episodes=256,
    action_mode="deterministic",
)
```

The evaluation seed controls environment sampling and random draws by the policy in PyTorch. Evaluation and recording restore the caller's CPU and CUDA random number generator states afterward. A custom policy that uses another CUDA device declares it through `inference_device`. Because seeded calls share process-wide generators, concurrent training and evaluation require separate processes.

The evaluator returns the first episode from each world in order of world index. Worlds that finish early continue to simulate until the remaining worlds finish, but subsequent rewards, successes, and episodes do not enter the results. The evaluator rejects `num_episodes > num_envs`. Smaller runs support development checks and fall outside the canonical protocol.

`action_mode` records the policy's configured action mode. It neither forces deterministic actions nor calls `policy.eval()`. Neural-network policies therefore require explicit configuration for evaluation, including frozen observation normalization.

A complete protocol report combines all five seeds. The [five-seed reporting example](api.md#five-seed-report) shows how to aggregate the results and export them as JSON.

## Morphology population

The registered tasks share a fixed pool of 50 morphologies generated with seeds `42000` through `42049`. Evaluation seeds `1000` through `1004` control sampling from this pool and randomization within each task. They do **not** generate unseen morphologies. Protocol 0.1 therefore measures performance on the shared population and makes no claim about generalization to held-out morphologies.

Variation across evaluation seeds reflects how a given policy performs as the sampled conditions change. It does not measure variation across independently trained policies. Each study selects and reports its own training budget and number of training seeds.

A study of generalization to unseen morphologies requires a separate pool, configured through `unit_start_locations` with pool seeds disjoint from those used in training. The configuration and scores for this custom variant must be reported separately from the canonical suite.

## Policy information boundary

During evaluation, an actor may use only `local_obs`, `global_obs`, and `agent_mask`. The protocol excludes `hidden_local_vars`, `hidden_global_vars`, simulator state, future reset state, and reward decomposition terms from actor inputs. Recurrent policies must reset their state wherever `episode_starts` is true.

The same restrictions apply to centralized, partially centralized, and decentralized actors. Actors may combine permitted observations from any agents in the same world, including through attention or communication. Reports must specify which observations can influence each agent's action and what restrictions apply to communication.

Critics may use privileged variables during training. These variables must remain unavailable to the evaluated actor regardless of its architecture.

## Reproducibility checklist

A reproducible comparison includes the following information in a publication or experiment record.

- Package version and Git commit
- Benchmark ID, scenario maturity, and protocol version
- All scenario or episode-length overrides, if any (canonical results use none)
- Policy checkpoint, model architecture, access to other agents' observations, communication restrictions, and deterministic or stochastic action mode
- PyTorch, MuJoCo, MuJoCo Warp, Warp, CUDA, driver, and GPU versions
- Raw `EvaluationResult.to_dict()` outputs for all five seeds

Changing active-unit distributions, morphology pools, connector semantics, observations, rewards, termination conditions, or physics parameters creates a different benchmark variant.

`metadata.benchmark_maturity` records the maturity of the registered task at evaluation time. This label does not validate custom overrides. Additional testing can change the label without changing task behavior, so reproducing a run still requires the version identifiers.

`EvaluationResult.to_dict()` includes a `metadata` field with the runtime package versions, Python version, platform, device, GPU name, and CUDA runtime. It also records the resolved environment settings, requested overrides, actual world count, episode limit, action mode, and any policy metadata and source revision supplied by the caller.

The caller supplies the checkpoint identifier or hash and architecture in `policy_metadata` and the benchmark Git commit in `source_revision`. The evaluator does not collect the NVIDIA driver version, so the experiment record must include it separately.

`metadata.canonical_scenario` is false if a run overrides scenario or environment settings or changes the episode limit. Even overrides that affect only performance trigger this flag for review. `metadata.canonical_evaluation` additionally requires 256 worlds, a protocol seed, and a declaration of deterministic actions. Both flags apply to a single seed. A complete report still requires all five seeds. For custom runs, the top-level `benchmark_id` identifies only the base task, so reports must also list the overrides.
