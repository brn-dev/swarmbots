# SwarmBots documentation

SwarmBots is a GPU-accelerated continuous control benchmark for multi-agent reinforcement learning. Each agent controls the movement and physical connections of one simulated modular robot. The tasks cover cooperative locomotion, exploration under partial observability, and payload transport.

The [versioned release guides](https://github.com/brn-dev/swarmbots/tree/v0.1.0a5/docs) cover the APIs, presets, and tools in the published package.

## Using the benchmark

1. Choose a research task from the [scenario catalog](scenarios.md), including its observations, success conditions, and maturity.
2. [Install SwarmBots and run a smoke test](../README.md#install), with [GPU setup](gpu_setup.md) for CUDA runs.
3. Integrate a method through the [environment and policy API](api.md), or [train an included baseline](../examples/README.md#train-evaluate-and-record-a-preset).
4. Evaluate with the [benchmark protocol](benchmark_protocol.md), inspect [videos](recording.md), and compare [learning curves](log_plotting.md).

The [standalone PyTorch PPO example](../examples/README.md#train-without-the-included-learning-framework) shows how to use the environment and evaluator independently of `swarmbots.learn`. The baseline training examples save checkpoints, logs, evaluation results in JSON, and videos. Their single-seed evaluation can be extended to a [five-seed benchmark report](learning.md#five-seed-report-from-a-saved-checkpoint).

## Guides by topic

| Task | Guide |
| --- | --- |
| Tasks and success conditions | [Scenario catalog](scenarios.md) |
| Baseline RL algorithms and training settings | [Learning baselines](learning.md) |
| Runnable workflows and saved outputs | [Examples](../examples/README.md) |
| Checkpoint continuation | [Checkpoint continuation](learning.md#continue-a-checkpoint) |
| Custom policies and learning algorithms | [Python API](api.md) |
| Standalone PyTorch training | [Standalone PPO example](../examples/README.md#train-without-the-included-learning-framework) |
| Policy comparisons and score exports | [Benchmark protocol](benchmark_protocol.md), [five-seed report](api.md#five-seed-report) |
| MP4 recording | [Recording](recording.md) |
| Learning curves and training-seed comparisons | [Log plotting](log_plotting.md) |
| Task listing and installed utilities | [Command-line tools](tools.md) |
| CUDA and compilation setup | [GPU setup and troubleshooting](gpu_setup.md) |
| Related research and citations | [Benchmarks and modular robots](references.md#related-benchmarks-and-modular-robots), [algorithm papers](references.md#algorithm-origins), [BibTeX](../references.bib) |

## Model reference

The baseline suite includes methods based on PPO, MAPPO, MAT, SAC, DDPG, and TD3. The [learning guide](learning.md) describes how SwarmBots adapts each method and which variants support communication, recurrence, or auxiliary prediction. The [experimental comparison reference](policy_parameters/model_scale.md#experimental-comparisons) identifies which settings differ between pairs of models.

The [methods guide](https://docs.swarmbots.dev/methods/?variant=tmasac#layers) shows the architecture, layer dimensions, and parameter counts of each training preset. The [diagram guide](policy_parameters/diagrams/README.md) explains the notation. The [model layouts](policy_parameters/model_scale.md) describe how the presets are sized, and the [parameter inspection guide](policy_parameters/README.md) explains how to reproduce the measurements locally.

## Version status and help

**SwarmBots is in alpha.** Following internal testing, the fixed-wall tasks, partially observable wall tasks, and FindOpening have beta status. All other tasks, including WallMixed, remain in alpha. [Scenario maturity and versioning](scenarios.md#scenario-maturity-and-versioning) explains how changes across revisions affect comparisons.

Bug reports and feedback are welcome through [GitHub issues](https://github.com/brn-dev/swarmbots/issues) or by email to [Dominik Baron](mailto:dominik.b4ron@gmail.com). The task ID, version or commit, configuration, seed, and observed behavior help reproduce a reported issue.
