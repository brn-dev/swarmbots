# GPU setup

SwarmBots uses NVIDIA CUDA through PyTorch and MuJoCo Warp. A recent NVIDIA driver is required. The command `nvidia-smi` should list the GPU that will run the simulations.

The [source checkout](#source-checkout) specifies its CUDA dependencies. Projects that install the [published package](#using-the-published-package) select those dependencies separately. After installation, the verification commands for [Linux](#linux) and [Windows](#windows) identify the GPU and run a compiled simulation.

During training, evaluation, and recording on CUDA, SwarmBots compiles the environment's tensor operations by default. The training example's `--compile` flag also enables compilation of the policy and auxiliary model. The CLI smoke test uses eager execution by default, so it can succeed even if the compiler is missing. The verification commands below include `--compiled` to test the compiler as well.

## Source checkout

The following command installs the locked dependencies, including the default `cuda` group.

```bash
uv sync --locked
```

On Windows and Linux, this selects PyTorch `2.13.0+cu132`. Windows also installs `triton-windows==3.7.1.post27`. Linux receives its matching Triton dependency from PyTorch. Other platforms use PyPI's PyTorch build.

Subsequent runs of `uv sync` retain the CUDA build and Windows Triton without local configuration changes or a manual PyTorch reinstall. The same PyTorch build supports CPU execution with `--device cpu`. The optional flags `--extra wandb` and `--extra prompt` install logging and interactive training prompts, respectively.

The Windows tests used Python 3.13, PyTorch `2.13.0+cu132`, MuJoCo `3.10.0`, MuJoCo Warp `3.10.0.1`, Warp `1.14.0` and `triton-windows==3.7.1.post27` on an RTX 5070 Ti.

## Using the published package

The PyPI package declares a standard PyTorch dependency. The configuration below selects the tested CUDA build in the application project's `pyproject.toml`. Merge these entries with any existing uv tables.

```toml
[tool.uv.sources]
torch = [
    { index = "pytorch-cu132", marker = "sys_platform == 'win32' or sys_platform == 'linux'" },
]

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true
```

The following commands add PyTorch and the matching Windows compiler dependency to the project.

```bash
uv add "torch==2.13.0"
uv add "triton-windows==3.7.1.post27; sys_platform == 'win32'"
uv sync
```

The explicit index applies only to PyTorch. Other packages still come from PyPI, and subsequent syncs preserve this selection. [uv's PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) covers other CUDA builds and their driver requirements.

## Linux

Linux requires a C++ compiler such as GCC, available through the distribution's package manager. The CUDA build of PyTorch supplies the matching version of Triton. After installation, these commands check the PyTorch build, identify the GPU, and run a compiled smoke test.

```bash
.venv/bin/python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
.venv/bin/swarmbots smoke SwarmBots-WallEasy-v0 --device cuda --num-envs 2 --compiled
```

### Headless video recording

The first training example records videos after evaluation. Rendering requires EGL/OpenGL system libraries, which the simulation smoke test does not check.

The project's continuous integration workflow installs the following packages on Debian or Ubuntu.

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libegl1 libegl-mesa0 libgl1-mesa-dri
```

SwarmBots selects `MUJOCO_GL=egl` automatically on Linux when no display or backend override is present. Other distributions require equivalent EGL/OpenGL packages and a working driver rendering backend.

## Windows

Windows requires Visual Studio Build Tools with **Desktop development with C++** and a Windows SDK. Run the verification commands from the **x64 Native Tools Command Prompt** so that `cl.exe` and the SDK are available.

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
.venv\Scripts\swarmbots.exe smoke SwarmBots-WallEasy-v0 --device cuda --num-envs 2 --compiled
```

PyTorch 2.13 uses Triton 3.7. Consult the [Triton Windows compatibility table](https://github.com/triton-lang/triton-windows#3-pytorch) before changing either version.

## What the smoke test checks

By default, the smoke test runs the simulation and lets the robots settle after each reset using eager PyTorch operations. With `--compiled`, it compiles both the environment's tensor operations and the scenario's reward calculations. The first run can take longer while the kernels compile.

A compiler error stops the test. The JSON summary reports `"compiled": true` only after the environment completes a simulation step.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `swarmbots` is not found | Use `.venv/bin/swarmbots` on Linux or `.\.venv\Scripts\swarmbots.exe` on Windows, from the project root. |
| PyTorch's CUDA check fails | Check `nvidia-smi`, then verify that CUDA PyTorch is installed in the same environment. Windows application projects need the [published-package configuration](#using-the-published-package). |
| Simulation works but `--compiled` fails | Check the C++ compiler and matching Triton setup in the platform instructions above. On Windows, use the x64 Native Tools Command Prompt. |
| The first run takes a long time | Kernel compilation can take longer on the first invocation. Start with two worlds and check the final summary. |
| A run exceeds GPU memory | Use a smaller model such as `--model-scale 2.5M` or a compatible parallel workload such as `--num-envs 512` with the default replay settings. `--eval-envs` controls evaluation memory. |
| Simulation succeeds but headless recording fails | Check the [EGL/OpenGL prerequisites](#headless-video-recording) and driver rendering backend. The smoke test does not render video. |

The command `swarmbots smoke SwarmBots-WallEasy-v0 --device cpu --num-envs 2` checks the simulation on the CPU. It does not verify CUDA or compilation. If setup still fails, a [bug report](https://github.com/brn-dev/swarmbots/issues) should include the full command, error message, Python and PyTorch versions, GPU model, and driver version.
