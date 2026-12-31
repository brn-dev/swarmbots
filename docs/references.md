# Related papers and references

The [related benchmarks](#related-benchmarks-and-modular-robots) differ in what each agent controls and how robots interact. The [algorithm references](#algorithm-origins) describe how SwarmBots adapts each method. Citation keys correspond to entries in [`references.bib`](../references.bib).

## What to cite

**Benchmark.** Baron, D. (2026). [*SwarmBots: a GPU-accelerated multi-agent continuous control benchmark with transformer baselines*][swarmbots_thesis]. Master's thesis, Johannes Kepler University Linz. `swarmbots_thesis`

The thesis reports the original experiments on locomotion, exploration and generalization to different swarm sizes. The [software citation](../CITATION.cff) identifies the benchmark implementation. A reproducible report also gives the package version, Git commit and scenario settings.

**Learning methods.** A study using an included learner should cite the source papers for the algorithm and any [components](#reusable-learning-components) used. For example, the standard TMASAC architecture draws on the thesis, SAC and MAT (`\cite{swarmbots_thesis,sac,sacapps,mat}`). The [learning guide](learning.md#differences-from-the-original-multi-agent-methods) describes how team rewards, observation access and parameter sharing affect comparisons with the original methods.

## Related benchmarks and modular robots

### Multi-Agent MuJoCo

Peng et al. (2021). [*FACMAC: Factored Multi-Agent Centralised Policy Gradients*](https://proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract.html). NeurIPS. `peng2021facmac`

The paper introduces Multi-Agent MuJoCo. In its HalfCheetah tasks, agents control different joints of one body. In SwarmBots each agent controls a complete robot. Connecting or releasing a robot changes how forces propagate through the group during an episode.

### VMAS

Bettini et al. (2024). [*VMAS: A Vectorized Multi-agent Simulator for Collective Robot Learning*](https://link.springer.com/chapter/10.1007/978-3-031-51497-5_4). Distributed Autonomous Robotic Systems (DARS 2022). `bettini2022vmas`

VMAS simulates many two-dimensional environments in parallel. Its Transport and Passage tasks offer comparisons for cooperative pushing and movement through gaps. The [SwarmBots scenarios](scenarios.md) also involve three-dimensional contacts, body orientation and physical links between robots.

### Learning to assemble and move

Pathak et al. (2019). [*Learning to Control Self-Assembling Morphologies: A Study of Generalization via Modularity*](https://proceedings.neurips.cc/paper/2019/hash/c26820b8a4c1b3c2aa868d6d57e14a79-Abstract.html). NeurIPS. `pathak2019learning`

The limbs start disconnected and learn when to link and unlink. In the standing task, the authors train a controller with six limbs and test it with four and twelve. The SwarmBots thesis also tests transfer across group sizes. In the wall tasks, success requires every active robot to cross, including those that detach.

### Particle robots and object manipulation

Shen et al. (2022). [*A Deep Reinforcement Learning Environment for Particle Robot Navigation and Object Manipulation*](https://doi.org/10.1109/ICRA46639.2022.9811965). ICRA. [Open manuscript](https://par.nsf.gov/servlets/purl/10447915). `shen2022deepparticlerobot`

The particles in DeepParticleRobot expand and contract while magnetic attraction holds the group together. Both this system and the SwarmBots payload tasks require coordinated contact with an object. In SwarmBots the policy can also change the connections between the robots pushing it.

### Locomotion across robot configurations

Christensen, Schultz and Stoy (2013). [*A Distributed and Morphology-Independent Strategy for Adaptive Locomotion in Self-Reconfigurable Modular Robots*](https://doi.org/10.1016/j.robot.2013.05.009). Robotics and Autonomous Systems, 61(9), 1021–1035. `christensen2013adaptive`

The modules adapt their gait online using a shared velocity reward. The [standard SwarmBots protocol](benchmark_protocol.md#morphology-population) evaluates a fixed policy on the same pool of 50 assemblies used for training. Testing zero-shot transfer to unseen assemblies requires a separate evaluation pool.

## Algorithm origins

The links below lead to the source papers and [model diagrams](https://docs.swarmbots.dev/methods/) for each family.

- **On-policy** · [PPO](#ppo) · [MAPPO](#mappo) · [MAT](#mat)
- **Off-policy** · [MADDPG](#maddpg) · [MATD3](#matd3) · [MASAC](#masac) · [TMASAC](#tmasac) · [TMATD3](#tmatd3)

### PPO

Schulman et al. (2017). [*Proximal Policy Optimization Algorithms*][ppo]. `ppo`

The [joint PPO policy](https://docs.swarmbots.dev/methods/?variant=ppo#architecture) clips the likelihood ratio of the joint action. MAPPO and MAT apply the PPO clipping rule separately to each robot's ratio, using the same team advantage for all active robots.

### MAPPO

Yu et al. (2022). [*The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*][mappo]. NeurIPS. `mappo`

The paper studies PPO with decentralized policies and centralized value estimation in cooperative games. In the [SwarmBots MAPPO presets](https://docs.swarmbots.dev/methods/?variant=mappo__deepset_critic#architecture), each robot applies the same actor to its own observations and public task variables. A [Deep Set](#reusable-learning-components) critic combines information across robots to estimate one team value.

The [shared variant](https://docs.swarmbots.dev/methods/?variant=mappo__shared#architecture) also trains the per-robot encoder through the value and prediction losses. The thesis used MAT with attention disabled for its MAPPO comparison. The current MAPPO presets use a separate implementation.

### MAT

Wen et al. (2022). [*Multi-Agent Reinforcement Learning is a Sequence Modeling Problem*][mat]. NeurIPS. `mat`

The Multi-Agent Transformer (MAT) generates actions in sequence, so a robot's action can depend on actions already sampled for other robots in the same control step. [MAT-Orig](https://docs.swarmbots.dev/methods/?variant=mat_orig#architecture) adapts this decoder to a team value objective. [MAT-Dec](https://docs.swarmbots.dev/methods/?variant=mat_dec#architecture) follows the paper's decentralized actor ablation.

The [thesis][swarmbots_thesis] describes two further designs in section 4.2. [MAT-IND](https://docs.swarmbots.dev/methods/?variant=mat_ind#architecture) uses attention over observations and samples actions in parallel. [MAT-QCX](https://docs.swarmbots.dev/methods/?variant=mat_qcx#architecture) retains sequential sampling and pairs each previous action with features of the robot that took it. The thesis also studies recurrent MAT-IND.

### MADDPG

- Lillicrap et al. (2016). [*Continuous Control with Deep Reinforcement Learning*][lillicrap2016continuous]. ICLR. `lillicrap2016continuous`
- Lowe et al. (2017). [*Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments*][lowe2017multiagent]. NeurIPS. `lowe2017multiagent`

DDPG learns a deterministic policy from a replay buffer using target networks. MADDPG extends it to multiple agents with critics that can observe their joint action. The [SwarmBots implementation](https://docs.swarmbots.dev/methods/?variant=maddpg__deepset_critic#architecture) shares one local actor across robots and estimates a single team Q value.

### MATD3

- Fujimoto, van Hoof and Meger (2018). [*Addressing Function Approximation Error in Actor-Critic Methods*][fujimoto2018addressing]. ICML. `fujimoto2018addressing`
- Ackermann et al. (2019). [*Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics*][ackermann2019reducing]. `ackermann2019reducing`

TD3 uses the smaller of two target Q estimates, smooths target actions and delays policy updates. Ackermann et al. apply these ideas to centralized multi-agent critics. The [SwarmBots MATD3 presets](https://docs.swarmbots.dev/methods/?variant=matd3__deepset_critic#architecture) use two team Q heads with a common critic encoder.

### MASAC

- Haarnoja et al. (2018a). [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*][sac]. ICML. `sac`
- Haarnoja et al. (2018b). [*Soft Actor-Critic Algorithms and Applications*][sacapps]. `sacapps`

The first paper introduces soft actor-critic (SAC), which optimizes expected reward and policy entropy. The second describes how to tune the entropy coefficient during training. [MASAC](https://docs.swarmbots.dev/methods/?variant=masac__deepset_critic#architecture) applies these updates to a shared local actor and a centralized critic. The registered presets pool the active robots' observations and actions with a Deep Set encoder.

### TMASAC

Baron (2026), [section 4.3][swarmbots_thesis]. `swarmbots_thesis` · `sac` · `sacapps` · `mat`

[TMASAC](https://docs.swarmbots.dev/methods/?variant=tmasac#architecture) combines [SAC](#masac) with an actor based on [MAT](#mat). The actor samples actions in parallel. The critic uses attention over observation–action pairs and pools the active robots' features to estimate two team Q values. The thesis describes the original design and its recurrent extensions. The [shared encoder preset](https://docs.swarmbots.dev/methods/?variant=tmasac__shared#architecture) is a later addition.

### TMATD3

[TMATD3](https://docs.swarmbots.dev/methods/?variant=tmatd3#architecture) is a SwarmBots baseline developed after the thesis. It combines the [TD3 and MATD3 updates](#matd3) with the transformer critic architecture described for [TMASAC](#tmasac). Its actor can use attention across robots or operate [locally](https://docs.swarmbots.dev/methods/?variant=tmatd3_dec#architecture). The source papers cover these components individually. `fujimoto2018addressing` · `ackermann2019reducing` · `swarmbots_thesis`

## Deterministic-baseline implementation sources

The implementation checks used [OpenAI's MADDPG](https://github.com/openai/maddpg), [Ackermann's MATD3](https://github.com/JohannesAck/MATD3implementation) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). SwarmBots implements the training loop, replay buffer, masking, normalization and checkpointing independently.

In the original MADDPG and MATD3 implementations, each agent has its own actor and critic. An actor update replaces that agent's action in a joint action sampled from replay. The shared SwarmBots actor instead computes fresh actions for all active robots and receives gradients through the entire joint action. The [model guide](policy_parameters/README.md) gives the critic architecture and parameter counts.

## TMASAC and related work

Several earlier methods use attention in multi-agent SAC. They differ in which agents exchange information and which value the critic estimates. Section 4.3.1 of the [thesis][swarmbots_thesis] compares these designs with TMASAC.

### MAAC

Iqbal and Sha (2019). [*Actor-Attention-Critic for Multi-Agent Reinforcement Learning*](https://proceedings.mlr.press/v97/iqbal19a.html). ICML. `maac`

MAAC uses local actors and centralized critics that attend to other agents' observations and actions. Each critic estimates a value for one agent. TMASAC pools information across active robots to estimate a team value.

### SACHA

Lin and Ma (2023). [*SACHA: Soft Actor-Critic with Heuristic-Based Attention for Partially Observable Multi-Agent Path Finding*](https://arxiv.org/abs/2307.02691). `sacha`

SACHA's actor and critic attend to nearby agents within view. The actor receives shortest-path distance maps for those agents. The standard TMASAC actor attends to public observations from all active robots.

### MDAC

Xu, Zheng and Wang (2025). [*MDAC: Multi-Agent Distributional Soft Actor-Critic with Attention for Warehouse Task Coordination*](https://doi.org/10.1145/3746709.3746860). `mdac`

MDAC applies attention in the actor and critic for warehouse coordination. The critic predicts a distribution of returns. Each TMASAC critic head predicts a scalar team value.

### MATRS

Ge et al. (2025). [*Transformer-Based Soft Actor–Critic for UAV Path Planning in Precision Agriculture IoT Networks*](https://doi.org/10.3390/s25247463). `matrs`

MATRS pairs local actors with a transformer critic that flattens the agents' features into one vector. The closest SwarmBots variant is [TMASAC with a decentralized actor](https://docs.swarmbots.dev/methods/?variant=tmasac_dec#architecture). Its critic pools active robot features, so the input width of the final value head stays fixed as the swarm size changes.

## Reusable learning components

Sections 4.4 and 4.5 of the [thesis][swarmbots_thesis] describe two SwarmBots extensions. Next-observation prediction (NOP) trains the network to predict changes in continuous public observations and the next values of binary flags. Signed-Magnitude Beta (SMB) models the sign and magnitude of a continuous action separately.

- **Attention.** Vaswani et al. (2017), [*Attention Is All You Need*][attiayn]. In the transformer presets, attention lets each robot's representation depend on observations from other active robots. `attiayn`
- **Set aggregation.** Zaheer et al. (2017), [*Deep Sets*][deepsets]. Pooling robot features gives the team critic a fixed-size input that is invariant to the order of those features. `deepsets`
- **LSTM.** Hochreiter and Schmidhuber (1997), [*Long Short-Term Memory*][lstm]. Recurrent variants keep a separate state for each robot across control steps. `lstm`
- **sLSTM and mLSTM.** Beck et al. (2024), [*xLSTM: Extended Long Short-Term Memory*][xlstm]. The sLSTM variant of TMASAC uses the scalar memory cell described in this paper. `xlstm`
- **Beta policies.** Chou et al. (2017), [*Improving Stochastic Policy Gradients in Continuous Control with Deep Reinforcement Learning Using the Beta Distribution*](https://proceedings.mlr.press/v70/chou17a.html). A Beta distribution models bounded actions and supplies the magnitude distribution in SMB. `betapolicy`
- **Gumbel–Softmax.** Jang et al. (2017), [*Categorical Reparameterization with Gumbel-Softmax*](https://openreview.net/forum?id=rkE3y85ee). Gumbel SMB uses the straight-through estimator to train the discrete sign choice. `gumbelsoftmax`
- **Exploration.** Raffin et al. (2022), [*Smooth Exploration for Robotic Reinforcement Learning*](https://proceedings.mlr.press/v164/raffin22a.html). The optional generalized state-dependent exploration mechanism (gSDE) makes the exploration noise depend on the policy's input features. `gsde`

## Scientific software

| Software | Role in SwarmBots | Reference and BibTeX key |
| --- | --- | --- |
| **Stable-Baselines3 (SB3)** | Reference implementation for DDPG and TD3 | Raffin et al. (2021), [*Stable-Baselines3: Reliable Reinforcement Learning Implementations*](https://jmlr.org/papers/v22/20-1364.html), `stable-baselines3`; [official repository](https://github.com/DLR-RM/stable-baselines3). |
| **Gymnasium** | Environment spaces and reset/step conventions | Towers et al. (2024), [*Gymnasium: A Standard Interface for Reinforcement Learning Environments*](https://arxiv.org/abs/2407.17032), `gymnasium`, using the citation supplied by the [maintainers](https://github.com/Farama-Foundation/Gymnasium#citation). |
| **MuJoCo** | Physics models and simulation engine | Todorov, Erez, and Tassa (2012), [*MuJoCo: A Physics Engine for Model-Based Control*](https://doi.org/10.1109/IROS.2012.6386109), `todorov2012mujoco`. |
| **MuJoCo Warp (MJWarp)** | GPU-vectorized MuJoCo simulation backend | Google DeepMind and NVIDIA, [*MuJoCo Warp*](https://github.com/google-deepmind/mujoco_warp), `mujoco_warp`. This entry credits the software project through its official repository. |
| **NVIDIA Warp** | GPU kernels and simulation data operations | Macklin (2022), [*Warp: A High-performance Python Framework for GPU Simulation and Graphics*](https://github.com/NVIDIA/warp), `warp`, following the project's [preferred citation](https://github.com/NVIDIA/warp/blob/main/CITATION.cff). |
| **PyTorch** | Tensor operations, neural networks, automatic differentiation and training | Paszke et al. (2019), [*PyTorch: An Imperative Style, High-Performance Deep Learning Library*](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html), `pytorch`. |

Software citations identify each project and its scientific foundations. Reproducing an experiment, particularly a comparison of simulation throughput, also requires the installed versions of `gymnasium`, `mujoco`, `mujoco-warp`, `warp-lang`, and `torch`. The [benchmark protocol](benchmark_protocol.md) specifies the runtime information to report. [`pyproject.toml`](../pyproject.toml) records the package's dependency constraints.

[swarmbots_thesis]: https://dominikbaron.eu/thesis/MSc%20Thesis.pdf "Baron (2026)"
[ppo]: https://arxiv.org/abs/1707.06347 "Schulman et al. (2017)"
[mappo]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html "Yu et al. (2022)"
[mat]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/69413f87e5a34897cd010ca698097d0a-Abstract-Conference.html "Wen et al. (2022)"
[lillicrap2016continuous]: https://arxiv.org/abs/1509.02971 "Lillicrap et al. (2016)"
[lowe2017multiagent]: https://arxiv.org/abs/1706.02275 "Lowe et al. (2017)"
[fujimoto2018addressing]: https://proceedings.mlr.press/v80/fujimoto18a.html "Fujimoto et al. (2018)"
[ackermann2019reducing]: https://arxiv.org/abs/1910.01465 "Ackermann et al. (2019)"
[sac]: https://proceedings.mlr.press/v80/haarnoja18b.html "Haarnoja et al. (2018a)"
[sacapps]: https://arxiv.org/abs/1812.05905 "Haarnoja et al. (2018b)"
[attiayn]: https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html "Vaswani et al. (2017)"
[deepsets]: https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html "Zaheer et al. (2017)"
[lstm]: https://pubmed.ncbi.nlm.nih.gov/9377276/ "Hochreiter and Schmidhuber (1997)"
[xlstm]: https://proceedings.neurips.cc/paper_files/paper/2024/hash/c2ce2f2701c10a2b2f2ea0bfa43cfaa3-Abstract-Conference.html "Beck et al. (2024)"
