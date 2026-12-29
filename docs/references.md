# References and attribution

The references distinguish the original learning algorithms from their adaptations in SwarmBots. They also document related research on attention in multi-agent reinforcement learning and the scientific software used for simulation and training. [`references.bib`](../references.bib) contains the BibTeX entries for the works below. Citation keys appear in backticks.

## What to cite

- **Benchmark studies** should cite the software version described by [`CITATION.cff`](../CITATION.cff) and Dominik Baron's [SwarmBots master's thesis](https://resolver.obvsg.at/urn:nbn:at:at-ubl:1-108602) (`swarmbots_thesis`). The package version and Git commit identify the implementation used in the experiment.
- **Studies using an included learner** should also cite the original algorithm papers listed below. For TMASAC, the thesis describes the SwarmBots design, the SAC papers establish the learning algorithm, and the MAT paper provides the reference for the transformer policy architecture.
- **Comparisons with other attention-based multi-agent SAC methods** should cite the papers that introduced the ideas or architectures under discussion. Inclusion in the related work does not imply that SwarmBots implements those methods.
- **Implementation descriptions and runtime studies** should acknowledge the scientific software listed below and report the installed versions. Component citations depend on the recurrent modules, action distributions, and auxiliary objectives used in the experiment.

## Algorithm origins

| Included learner or design | Source and BibTeX key | Relationship to SwarmBots |
| --- | --- | --- |
| PPO (`ppo` and the on-policy learners) | Schulman et al. (2017), [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), `ppo` | PPO supplies the clipped on-policy optimization objective. |
| MAPPO (`mappo__deepset_critic`, `mappo__shared`) | Yu et al. (2022), [*The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html), `mappo`; also `ppo` | Multi-agent PPO with a decentralized per-agent actor and a centralized Deep Set critic. `mappo__shared` also trains the actor encoder through the value and prediction losses. |
| MAT (`mat_orig`) | Wen et al. (2022), [*Multi-Agent Reinforcement Learning Is a Sequence Modeling Problem*](https://proceedings.neurips.cc/paper_files/paper/2022/hash/69413f87e5a34897cd010ca698097d0a-Abstract-Conference.html), `mat`; also `ppo` | MAT introduces the transformer encoder and autoregressive generation of actions across agents. |
| MAT adaptations (`mat_ind`, `mat_dec`, `mat_qcx`, and their shared and recurrent variants) | Wen et al. (2022), `mat`; Baron (2026), `swarmbots_thesis`; also `ppo` | These variants build on MAT. The thesis describes the QCX decoder, independent action heads, and recurrent extensions. In `mat_dec`, SwarmBots uses a decentralized actor. |
| DDPG / MADDPG (`maddpg__deepset_critic`) | Lillicrap et al. (2016), [*Continuous Control with Deep Reinforcement Learning*](https://arxiv.org/abs/1509.02971), `lillicrap2016continuous`; Lowe et al. (2017), [*Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments*](https://arxiv.org/abs/1706.02275), `lowe2017multiagent` | Deterministic policy gradients, target actor/critic networks, and centralized multi-agent critics, adapted to a shared actor and scalar team reward. |
| TD3 / MATD3 (`matd3__deepset_critic`) | Fujimoto et al. (2018), [*Addressing Function Approximation Error in Actor-Critic Methods*](https://proceedings.mlr.press/v80/fujimoto18a.html), `fujimoto2018addressing`; Ackermann et al. (2019), [*Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics*](https://arxiv.org/abs/1910.01465), `ackermann2019reducing` | Twin critics, delayed actor/target updates, and target-action smoothing applied to centralized joint-action team values. |
| SAC (`masac__deepset_critic` and TMASAC) | Haarnoja et al. (2018), [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*](https://proceedings.mlr.press/v80/haarnoja18b.html), `sac`; [*Soft Actor-Critic Algorithms and Applications*](https://arxiv.org/abs/1812.05905), `sacapps` | Sources of the off-policy maximum-entropy actor-critic algorithm and automatic temperature tuning. MASAC uses decentralized shared actors and MLP or Deep Set team critics. |
| TMATD3 (`tmatd3`, `tmatd3_dec`) | Foundations `fujimoto2018addressing`, `ackermann2019reducing`, `mat`, `attiayn`; architectural components `swarmbots_thesis`, `deepsets` | SwarmBots adds TMATD3 as a baseline combining TD3 with TMASAC's transformer critic and either a transformer or a decentralized actor. The thesis does not propose TMATD3. |
| TMASAC and its variants (`tmasac*`) | Baron (2026), [*SwarmBots: a GPU-accelerated multi-agent continuous control benchmark with transformer baselines*](https://resolver.obvsg.at/urn:nbn:at:at-ubl:1-108602), master's thesis, Johannes Kepler University Linz, `swarmbots_thesis`; foundations `sac`, `sacapps`, `mat` | The thesis describes how TMASAC combines a transformer actor, twin action-conditioned transformer critics, active-agent masking, and set aggregation. It also describes the recurrent extensions. |
| Next-observation prediction (NOP) and Signed-Magnitude Beta (SMB) | Baron (2026), `swarmbots_thesis` | The thesis introduces these SwarmBots extensions. The component references below identify the underlying methods. |

SwarmBots adapts the original multi-agent formulations to a cooperative team objective. MAT (including `mat_orig`), MAPPO, and MADDPG/MATD3 estimate a shared team value in place of separate values for individual agents. The deterministic baselines also optimize all active agents' current actions jointly through a team critic. The [differences from the original multi-agent methods](learning.md#differences-from-the-original-multi-agent-methods) affect how results compare with those of the original implementations.

Preset names alone cannot establish equivalence with experiments in the papers or the thesis. For example, the thesis labels a baseline with attention disabled as MAPPO. That baseline has no dedicated registered preset. The current `mappo__deepset_critic` preset selects the separate MAPPO implementation. The [learning guide](learning.md) defines the current presets. Comparisons should report the configuration actually used and any relevant adaptations.

## Deterministic-baseline implementation sources

The implementation checks used [OpenAI's MADDPG](https://github.com/openai/maddpg), [Johannes Ackermann's MATD3 implementation](https://github.com/JohannesAck/MATD3implementation), and [Stable-Baselines3's TD3/DDPG implementation](https://github.com/DLR-RM/stable-baselines3) as references. SwarmBots runs independently of these repositories. The citation for the SB3 implementation is Raffin et al. (2021), [*Stable-Baselines3: Reliable Reinforcement Learning Implementations*](https://jmlr.org/papers/v22/20-1364.html), `stable-baselines3`. It complements the algorithm papers listed above.

The original MADDPG and MATD3 implementations use a separate actor and critic for each agent. When updating one actor, they replace only that agent's action in the joint action sampled from replay. In SwarmBots, the agents share actor parameters, and the actor update optimizes a scalar team Q value through the current actions of all active agents. These baselines use SwarmBots' PyTorch implementations of replay, masking, normalization, and checkpointing.

DDPG uses one critic, updates the actor without delay, and omits target smoothing. TD3 uses two independent critics and smooths target actions. Comparisons should identify the adaptation to a shared actor, the critic architecture, and the hidden dimensions available through [parameter inspection](policy_parameters/README.md). Studies using a Deep Set critic should also cite `deepsets`.

## TMASAC and related work

Research on attention in multi-agent SAC actors and critics predates TMASAC. Chapter 3, “Methods,” of the [thesis](https://resolver.obvsg.at/urn:nbn:at:at-ubl:1-108602) relates the TMASAC design to this work. The studies below differ in where they apply attention, how they estimate values, and which task information they use.

| Work | Relevant prior contribution | Relationship to the thesis's TMASAC design |
| --- | --- | --- |
| **MAAC:** Iqbal and Sha (2019), [*Actor-Attention-Critic for Multi-Agent Reinforcement Learning*](https://proceedings.mlr.press/v97/iqbal19a.html), `maac` | SAC-based learning with attention in centralized per-agent critics and decentralized actors. | Early precedent for attending to other agents' observation-action information. TMASAC uses a transformer actor over joint public observations and scalar team critics. |
| **SACHA:** Lin and Ma (2023), [*SACHA: Soft Actor-Critic with Heuristic-Based Attention for Partially Observable Multi-Agent Path Finding*](https://arxiv.org/abs/2307.02691), `sacha` | Heuristic-based attention in SAC actors and agent-centered critics for partially observable path finding. | Precedent for attention in both policy and value estimation, with task-specific heuristic inputs. |
| **MDAC:** Xu, Zheng, and Wang (2025), [*MDAC: Multi-Agent Distributional Soft Actor-Critic with Attention for Warehouse Task Coordination*](https://doi.org/10.1145/3746709.3746860), `mdac` | Multi-head attention in actors and critics, a distributional critic, and action masking for warehouse coordination. | Precedent for attention in both SAC branches; its distributional value model differs from TMASAC's scalar team critics. |
| **MATRS:** Ge et al. (2025), [*Transformer-Based Soft Actor–Critic for UAV Path Planning in Precision Agriculture IoT Networks*](https://doi.org/10.3390/s25247463), `matrs` | A centralized transformer critic over per-agent observation-action tokens, paired with local MLP actors. | Close comparison for the critic architecture. The thesis contrasts its flattened critic output with TMASAC's masked set aggregation for variable active-agent counts. |

These papers document earlier uses of attention and transformers in SAC. The thesis remains the source for the specific TMASAC formulation in SwarmBots.

The following example illustrates how a methods section can attribute the standard feed-forward TMASAC design and acknowledge related work.

> The experiments used the SwarmBots implementation of TMASAC described by Baron (2026). It combines Soft Actor-Critic (Haarnoja et al., 2018) with transformer policies based on MAT (Wen et al., 2022). Related attention-based multi-agent SAC methods include MAAC, SACHA, MDAC, and MATRS.

The BibTeX citations are `\cite{swarmbots_thesis,sac,sacapps,mat}` for the design and its foundations and `\cite{maac,sacha,mdac,matrs}` for the related work. The following table lists additional citations for components used in a given configuration.

## Reusable learning components

| Component | Source and BibTeX key |
| --- | --- |
| Transformer attention | Vaswani et al. (2017), [*Attention Is All You Need*](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html), `attiayn` |
| Permutation-invariant critic aggregation | Zaheer et al. (2017), [*Deep Sets*](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html), `deepsets` |
| LSTM recurrent modules | Hochreiter and Schmidhuber (1997), [*Long Short-Term Memory*](https://www.bioinf.jku.at/publications/older/2604.pdf), `lstm` |
| sLSTM / mLSTM recurrent modules | Beck et al. (2024), [*xLSTM: Extended Long Short-Term Memory*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c2ce2f2701c10a2b2f2ea0bfa43cfaa3-Abstract-Conference.html), `xlstm` |
| Beta action policies, also a foundation for SMB | Chou et al. (2017), [*Improving Stochastic Policy Gradients in Continuous Control with Deep Reinforcement Learning Using the Beta Distribution*](https://proceedings.mlr.press/v70/chou17a.html), `betapolicy` |
| Straight-through Gumbel–Softmax used by Gumbel SMB | Jang et al. (2017), [*Categorical Reparameterization with Gumbel-Softmax*](https://openreview.net/forum?id=rkE3y85ee), `gumbelsoftmax` |
| Optional generalized state-dependent exploration (gSDE) | Raffin et al. (2022), [*Smooth Exploration for Robotic Reinforcement Learning*](https://proceedings.mlr.press/v164/raffin22a.html), `gsde` |

## Scientific software

| Software | Role in SwarmBots | Reference and BibTeX key |
| --- | --- | --- |
| **Stable-Baselines3 (SB3)** | Implementation reference for DDPG/TD3; not a runtime dependency | Raffin et al. (2021), [*Stable-Baselines3: Reliable Reinforcement Learning Implementations*](https://jmlr.org/papers/v22/20-1364.html), `stable-baselines3`; [official repository](https://github.com/DLR-RM/stable-baselines3). |
| **Gymnasium** | Environment spaces and reset/step conventions | Towers et al. (2024), [*Gymnasium: A Standard Interface for Reinforcement Learning Environments*](https://arxiv.org/abs/2407.17032), `gymnasium`, using the citation supplied by the [maintainers](https://github.com/Farama-Foundation/Gymnasium#citation). |
| **MuJoCo** | Physics models and simulation engine | Todorov, Erez, and Tassa (2012), [*MuJoCo: A Physics Engine for Model-Based Control*](https://doi.org/10.1109/IROS.2012.6386109), `todorov2012mujoco`. |
| **MuJoCo Warp (MJWarp)** | GPU-vectorized MuJoCo simulation backend | Google DeepMind and NVIDIA, [*MuJoCo Warp*](https://github.com/google-deepmind/mujoco_warp), `mujoco_warp`. This entry credits the software project through its official repository. |
| **NVIDIA Warp** | GPU kernels and simulation data operations | Macklin (2022), [*Warp: A High-performance Python Framework for GPU Simulation and Graphics*](https://github.com/NVIDIA/warp), `warp`, following the project's [preferred citation](https://github.com/NVIDIA/warp/blob/main/CITATION.cff). |
| **PyTorch** | Tensor operations, neural networks, automatic differentiation, and training | Paszke et al. (2019), [*PyTorch: An Imperative Style, High-Performance Deep Learning Library*](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html), `pytorch`. |

Software citations identify each project and its scientific foundations. Reproducing an experiment, particularly a comparison of simulation throughput, also requires the installed versions of `gymnasium`, `mujoco`, `mujoco-warp`, `warp-lang`, and `torch`. The [benchmark protocol](benchmark_protocol.md) specifies the runtime information to report. [`pyproject.toml`](../pyproject.toml) records the package's dependency constraints.
