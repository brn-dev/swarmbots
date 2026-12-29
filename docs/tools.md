# Command-line tools

The `swarmbots` command lists tasks, runs short simulations, and records policy videos. Separate commands inspect model architectures and plot training results.

| Command | Python module | Purpose |
| --- | --- | --- |
| `swarmbots` | `swarmbots.benchmark.cli` | `list` tasks, `describe` a task, `smoke` test simulation, and `record` policy videos |
| `swarmbots-inspect-policies` | `swarmbots.tools.inspect_policy_parameters` | Report policy parameter counts and layer dimensions |
| `swarmbots-diagram-policies` | `swarmbots.tools.diagram_policy_architectures` | Draw policy architectures and generate an offline gallery |
| `swarmbots-plot-logs` | `swarmbots.tools.plot_logs` | Plot scalar metrics from training logs |
| `swarmbots-plot-experiments` | `swarmbots.tools.plot_experiment_results` | Compare experiment groups and individual seeds |

Each command supports `--help`. The following examples run the same tools as Python modules in the active environment.

```bash
python -m swarmbots.tools.inspect_policy_parameters --help
python -m swarmbots.tools.diagram_policy_architectures --variants tmasac --scales 5M-2L
python -m swarmbots.tools.plot_logs runs/my-run --output plots/training.png
python -m swarmbots.tools.plot_experiment_results runs/my-experiment --output-dir plots/comparison
```

On Windows, use `.venv\Scripts\python.exe` or the corresponding command executable in `.venv\Scripts` when the environment is not activated.

Relative paths resolve from the working directory. The diagram tool builds the policies selected by `--variants` and `--scales` and writes parameter reports under `docs/policy_parameters/generated/<scale>/`. The gallery opens locally from `docs/policy_parameters/diagrams/index.html`. The `--output-dir` option changes the gallery directory.

In the checkout, `uv sync --extra plot` installs plotting dependencies. Log column inspection with `swarmbots-plot-logs --list-columns` does not require Matplotlib.

The [policy parameter sizing](policy_parameters/README.md), [diagram](policy_parameters/diagrams/README.md), and [log plotting](log_plotting.md) guides describe options and output formats.
