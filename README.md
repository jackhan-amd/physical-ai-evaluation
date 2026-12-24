# Physical AI policy feedback evaluation

Bounded feedback-loop checks on AMD Instinct GPUs. The repository connects a
small set of known native examples in two categories:

| Category | Pair | Smoke boundary |
|---|---|---|
| Action + Simulator | OpenVLA + LIBERO | Current image → action → environment step → new image |
| Action + Simulator | pi0.5 + LIBERO | Current cameras/state → action chunk → five environment steps → replan |
| Action + World model | MILE actor + MILE RSSM | Current latent state → action → predicted latent state → next action |

The scenarios use supplied tasks, initial states and native interfaces. They
are selected integrations, without a full policy/environment compatibility
matrix. All three feedback checks passed. See the [results](docs/results.md) for the
measured checks and actual captures. Task-success rates and throughput were not
measured.

## Physical AI on ROCm series

[Project overview and workflow](https://jackhan-amd.github.io/robotics/)

| Repository | Scope |
|---|---|
| [physical-ai-simulators](https://github.com/jackhan-amd/physical-ai-simulators) | GPU physics, rendering and environment scaling |
| [physical-ai-policies](https://github.com/jackhan-amd/physical-ai-policies) | Robot and driving policy inference, serving and fine-tuning |
| [physical-ai-worldmodels](https://github.com/jackhan-amd/physical-ai-worldmodels) | Future-observation and latent-state prediction |
| [physical-ai-evaluation](https://github.com/jackhan-amd/physical-ai-evaluation) | Action-to-environment feedback checks with pinned components |

## Component submodules

```bash
git clone --recurse-submodules https://github.com/jackhan-amd/physical-ai-evaluation.git
cd physical-ai-evaluation
git submodule update --init --recursive
```

| Submodule | Responsibility |
|---|---|
| `components/policies` | Policy sources, checkpoint preparation and standalone inference/fine-tuning recipes |
| `components/simulators` | Engine catalog, standalone simulator recipes and backend verification |
| `components/worldmodels` | World-model sources, checkpoints and standalone generation recipes |

Submodule commits are fixed and recorded in [components.lock.json](configs/components.lock.json).
The integration recipes retain each publisher's native environment dependency.
LIBERO's MuJoCo version is independent of the standalone GPU physics benchmark
configuration. Its physics and OSMesa rendering run on CPU in these checks;
policy inference runs on the Instinct GPU.

## Run a smoke

Follow [setup and execution](docs/recipes.md). Source checkouts, environments,
model weights, datasets and raw results stay outside this Git checkout. Public
commands use environment variables; deployment-specific wrappers stay local.

The [scenario registry](configs/scenarios.json) records the bounded workload.
[Results](docs/results.md) describe the accepted feedback checks and their limits. Exact worker identification is retained in local
run evidence; public smoke descriptions use AMD Instinct.

## Licensing

Our orchestration uses [MIT](LICENSE). Component repositories and external
model, simulator and dataset terms remain separate. See [LICENSES.md](LICENSES.md).

## Microduck native training check

[Native walking on ROCm](recipes/robotics/microduck/README.md) completed a bounded
GPU PPO update and official ONNX export check. BAM actuator and pendulum
validation are tracked independently in the simulator component. This native
training path is separate from the three feedback scenarios above.
