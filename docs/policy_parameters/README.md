# Policy parameter sizing

A model scale specifies a [fixed layout and a target parameter budget](model_scale.md). The measured count depends on the task because the dimensions of the observation and action spaces affect the input and output layers. Comparisons across methods therefore use the same task, scale and configuration overrides.

The [Layers and parameters view](https://docs.swarmbots.dev/methods/?variant=tmasac#layers) shows the measured layer dimensions and parameter counts for each preset on WallEasy. The [diagram guide](diagrams/README.md) explains the notation.

The [command-line tools](../tools.md) below generate local reports. All paths assume that the repository root is the working directory.

The following command builds the offline gallery and generates parameter reports for the current WallEasy presets.

```bash
swarmbots-diagram-policies
```

The generator saves the offline gallery at `docs/policy_parameters/diagrams/index.html` and the diagram exports in the same directory tree. Each run constructs the selected policies and writes new reports to `docs/policy_parameters/generated/<scale>/`. The generator measures each policy directly, so earlier reports have no effect on the results.

The option `--variants tmasac tmatd3 --scales 5M-2L` restricts the gallery to two variants at one scale. The `--include-hidden` flag adds optional presets to the default selection.

The inspector can also generate reports independently of the gallery. The commands below save a separate report for each fixed scale.

```bash
swarmbots-inspect-policies --model-scale 5M-2L --output-dir docs/policy_parameters/generated/5M-2L
swarmbots-inspect-policies --model-scale 5M-3L --output-dir docs/policy_parameters/generated/5M-3L
swarmbots-inspect-policies --model-scale 2.5M --output-dir docs/policy_parameters/generated/2.5M
swarmbots-inspect-policies --model-scale 10M-3L --output-dir docs/policy_parameters/generated/10M-3L
swarmbots-inspect-policies --model-scale 10M-4L --output-dir docs/policy_parameters/generated/10M-4L
swarmbots-inspect-policies --model-scale 10M-5L --output-dir docs/policy_parameters/generated/10M-5L
```

Each output directory contains a Markdown report, CSV tables and a compressed JSON file. The report groups parameters by the role of each module in the policy and by the operations it performs.

## Inspect policy parameters

```bash
swarmbots-inspect-policies SwarmBots-WallEasy-v0 --output-dir docs/policy_parameters/generated/5M-2L
swarmbots-inspect-policies SwarmBots-POWallMedium-v0 --variants tmasac tmasac__slstm tmasac__lstm
```

The first command measures all core presets on WallEasy and saves the results. The second compares three TMASAC variants on PO Wall Medium. By default, the inspector runs on the CPU in eager mode. It uses the same policy factory as training without allocating a trainer, replay buffer or optimizer.

The inspector counts shared parameters once and excludes buffers. It reports separate totals for the actor, critic, shared encoder, next-observation prediction (NOP), frozen target networks and any remaining parameters. The component tables distinguish recurrent modules, critic encoders and Q heads, as well as the projections, transition model and prediction heads used for NOP.

The processing tables exclude NOP and target networks. For the actor, critic and shared encoder, they classify parameters by operation. **MLP + linear** combines multilayer perceptrons and standalone linear projections. It includes transformer feed-forward blocks, SwiGLU gates, observation and latent projections, and action and value heads.

Query, key, value and output projections count toward attention. Recurrent modules include their input and gate projections. The tables also list normalization, embeddings and other parameters separately. These counts describe how the model allocates parameters across operations. Computational cost in FLOPs and effective model capacity require separate measurements.

**Trainable − NOP** subtracts trainable NOP parameters from the trainable total. It excludes all frozen parameters, including target networks. **Online total** excludes NOP and target networks but can include other frozen main-policy parameters.

Scale names refer to feed-forward models. In `mappo__shared`, `mat_ind__shared`, `mat_qcx__shared` and `tmasac__shared`, inference uses both the private actor and the shared encoder. Their counts sum to the total for inference.

Two architectural differences affect comparisons with recurrent models. Feed-forward MAT-QCX has two decoder blocks and narrower feed-forward layers in the encoder than the recurrent version, which has one decoder block. Fixed TMASAC layouts use different memory widths for LSTM and sLSTM to keep the total main-policy counts similar. The [comparability reference](model_scale.md#comparability-limits) identifies which components match across methods.

The inspector accepts `--include-hidden` to add the NOP controls and gated Deep Set presets. The option `--model-scale "5M-2L NOP1M"` selects a fixed layout, while `--model-scale custom` allows explicit widths. The flag `--no-nop` disables prediction. The options `--policy-kwargs`, `--scenario-kwargs` and `--env-kwargs` accept JSON settings for custom configurations.

With `--output-dir`, the inspector saves the Markdown report and the following data files.

- `counts.csv` and `components.csv` summarize the policy and its components.
- `layer_layout.csv` records module dimensions and parameter counts.
- `processing.csv` groups processing counts by role. `processing_components.csv` lists the classification of each module.
- `counts.json.gz` contains the complete results, including resolved hyperparameters and task shapes. Python reads the compressed file with `json.load(gzip.open(path, "rt", encoding="utf-8"))`.
