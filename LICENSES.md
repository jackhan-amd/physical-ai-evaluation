# External licenses

The repository's MIT license covers its orchestration code and documentation.
The three component submodules retain their own license notices. Their source,
checkpoint and dataset terms remain separate from ours.

| Dependency | Pinned source or notice |
|---|---|
| Policy component | [Notices](components/policies/LICENSES.md) |
| Simulator component | [Notices](components/simulators/LICENSES.md) |
| World-model component | [Notices](components/worldmodels/LICENSES.md) |
| LIBERO | [Native source and license](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c) |
| OpenVLA integration | [Pinned native evaluation code](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/libero) |
| OpenPI integration | [Pinned native LIBERO example](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero) |
| MILE integration | [Publisher license](components/worldmodels/licenses/mile-LICENSE) |

Adapters import native implementations from acquired checkouts. No checkpoint,
dataset, simulator binary or Python environment is redistributed. Generated
captures retain the applicable model and environment asset terms.

## Optional Microduck integration

The external [Microduck RL](https://github.com/pollen-robotics/microduck_rl) code is Apache-2.0; its designated mesh assets have separate [CC BY-NC-SA 4.0 terms](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md). The recipe fetches the original project without copying its implementation or assets into this repository.

The reviewed Microduck agent/environment configuration snapshots retain attribution to the pinned Apache-2.0 Microduck RL source. They contain configuration values and callable references; mesh assets and model weights remain in external storage.
