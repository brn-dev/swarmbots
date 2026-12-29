# Training-log plots

`swarmbots.plotting` reads the CSV logs produced by the included learners. It plots individual learning curves and compares methods across training seeds. Plotting requires neither a running simulator nor a GPU.

The following command installs the `plot` extra from the repository root.

```bash
uv sync --extra plot
```

The plotting functions accept a run directory containing `log.csv`, an individual CSV file, or a compressed CSV file (`.gz`, `.bz2`, `.xz`, or `.zip`). ZIP archives must contain one CSV, or exactly one file named `log.csv`.

## Plot one or more runs

```python
from swarmbots.plotting import plot_logs

figure = plot_logs(
    "runs/first-mappo",
    output_path="plots/mappo.png",
)
```

The path above matches `--run-dir runs/first-mappo` in the [training example](../examples/README.md#train-evaluate-and-record-a-preset). For automatically named runs, the path must include the scale, seed, and run subdirectories down to the directory that contains `log.csv`.

By default, the panels show exponential moving averages (EMAs) of episode return (`ep_rew_ema`) and, when available, success rate (`ep_success_rate_ema`). The log already expresses success rates as percentages. These curves describe training. The [benchmark evaluation](benchmark_protocol.md) measures the performance of the trained policy.

The next example overlays two runs and selects the scalar metrics to plot.

```python
import matplotlib.pyplot as plt
from swarmbots.plotting import log_columns, plot_logs

print(log_columns("runs/seed-42"))
figure = plot_logs(
    ["runs/seed-42", "runs/seed-43/log.csv.gz"],
    columns=["ep_rew_ema", "ep_len__mean"],
    labels=["Seed 42", "Seed 43"],
    std_columns={"ep_len__mean": "ep_len__std"},
    max_steps=100_000_000,
    title="Wall Easy",
    output_path="plots/seeds.pdf",
)
plt.close(figure)
```

`std_columns` associates each metric with its standard deviation from the same log rows. Blank cells remain missing. Explicitly requested columns must exist in every input log, although the default selection permits a missing success column. Histogram columns contain lists and cannot be plotted as scalar metrics.

Before smoothing, the plotting functions sort samples by the horizontal coordinate and keep the last finite value at each repeated coordinate. By default, they apply no further smoothing, including to the learner's EMA columns. Setting `smooth=0.05` applies an additional EMA to finite values and preserves gaps at missing cells.

The horizontal axis displays `timesteps` in millions and other numeric columns in their original units. The optional `max_steps` limit excludes later samples before plotting or aggregation. It applies only to numeric axes and has no default limit. The setting `x_column="timestamp"` selects ISO timestamps. For external CSV files with comma separators, the delimiter is `delimiter=","`.

## Compare methods across seeds

The example below groups runs by method regardless of the directory layout. The mapping keys supply the legend labels, and their insertion order determines the plotting order.

```python
from swarmbots.plotting import plot_experiment_results

result = plot_experiment_results(
    {
        "MAPPO": ["runs/mappo/seed-42", "runs/mappo/seed-43"],
        "TMASAC": ["runs/tmasac/seed-42", "runs/tmasac/seed-43"],
    },
    "plots/wall-easy",
    max_steps=100_000_000,
    colors={"MAPPO": "#0072B2", "TMASAC": "#D55E00"},
    linestyles={"MAPPO": "--"},
    reference_values={"ep_success_rate_ema": 100},
    formats=("png", "pdf"),
)
print(result.output_paths)
```

Each group can also refer to a single file, a run directory, or a directory containing runs for several seeds. Repeated paths within a group count only once. The function can also identify groups automatically from either of the following directory layouts.

```text
runs/wall-easy/
    mappo/
        seed-42/log.csv
        seed-43/log.csv.gz
    tmasac/
        seed-42/log.csv
        seed-43/log.csv

runs/single-seed/
    mappo/log.csv
    tmasac/log.csv
```

```python
result = plot_experiment_results("runs/wall-easy", "plots/wall-easy")
```

Discovery sorts groups and runs alphabetically and skips unrelated directories. Explicit paths that do not exist raise an error.

For each metric with finite values, the function saves `<metric>_grouped.png` and `<metric>_individual_runs.png`. If the success metric is absent, only the return plots appear. The `formats` option accepts `png`, `pdf`, and `svg`. The default resolution is 200 dpi. The function closes each figure after saving it. The returned object provides the loaded runs in `result.groups` and the generated filenames in `result.output_paths`.

To compare runs logged at different intervals, the function forms a common horizontal axis from all recorded coordinates. It linearly interpolates each run between its first and last finite samples, with no extrapolation beyond those endpoints. Interpolation can span gaps in a log. At repeated coordinates, the last finite sample takes precedence. A run with a single sample contributes only at that coordinate.

Each contributing run has equal weight in the mean. Where at least two runs contribute, shading extends one population standard deviation above and below the mean. The legend counts all runs with finite values for that metric, so fewer runs may contribute at a particular point on the curve.

## Customize figures and inspect statistics

```python
import matplotlib.pyplot as plt
from swarmbots.plotting import group_statistics, load_groups, plot_groups

groups = load_groups({"MAPPO": "runs/mappo", "TMASAC": "runs/tmasac"})
statistics = group_statistics(groups["MAPPO"], "ep_rew_ema")
print(statistics.x_values, statistics.mean, statistics.std, statistics.counts)

figure = plot_groups(groups, columns=["ep_rew_ema"], font_size=14)
figure.axes[0].set_ylim(bottom=0)
figure.savefig("plots/custom.svg")
plt.close(figure)
```

`load_log(path, columns=[...])` reads an individual `RunLog` with `path`, `label`, `x_column`, `x_values`, `series`, and `x_is_datetime`. `load_groups` returns a mapping of names to lists of these runs. Both readers support `x_column`, `delimiter`, and `max_steps`.

`plot_groups(..., individual_runs=True)` draws individual seed curves with shared group colors. Both figure helpers accept `smooth`, `title`, `ylabel_overrides`, `reference_values`, `font_size`, and `figsize`. `plot_groups` additionally accepts `colors` and `linestyles`; `plot_logs` accepts `labels`, `std_columns`, `output_path`, and `dpi`.

The library keeps the caller's Matplotlib backend. For a headless job, set `MPLBACKEND=Agg` or call `matplotlib.use("Agg")` before importing plotting functions. Use `plt.show()` for an interactive Matplotlib window, and close returned figures when finished.

## Command-line tools

```bash
swarmbots-plot-logs runs/first-mappo --output plots/mappo.png
swarmbots-plot-logs runs/my-run --list-columns
swarmbots-plot-logs runs/my-run --columns grad_norm_actor__mean grad_norm_critic__mean --x-column total_updates --output plots/gradients.png
swarmbots-plot-experiments runs/wall-easy --output-dir plots/wall-easy --formats png pdf
swarmbots-plot-experiments --group MAPPO runs/mappo/seed-42 runs/mappo/seed-43 --group TMASAC runs/tmasac/seed-42 runs/tmasac/seed-43
```

Gradient column names depend on the learner. The `--list-columns` option prints the names in a given log. Both tools support `--help`, custom metrics, a choice of horizontal axis, smoothing, and a cutoff. They use the headless Agg backend by default. The command `swarmbots-plot-logs --show` opens the saved figure. The [command-line guide](tools.md) lists equivalent Python module commands.
