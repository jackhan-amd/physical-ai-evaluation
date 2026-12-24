# Microduck walking on ROCm

Status: preparation in progress; no accepted GPU training run yet. Microduck is
not included in the validated feedback scenarios.

[Microduck RL](https://github.com/pollen-robotics/microduck_rl) trains PPO control
policies with mjlab and MuJoCo Warp. Its native walking task is
`Mjlab-Velocity-Flat-MicroDuck`. The upstream quickstart requires CUDA.
This integration keeps that task and its BAM actuator physics while testing the
public AMD HIP backends. It does not substitute a different robot or solver.

## Dependencies

Use Python 3.12, mjlab 1.3.0 and Torch 2.9.1. Exact Microduck source is in
[sources.json](sources.json). The independent
[BAM recipe](../../../components/simulators/recipes/bam/README.md) records
BAM, AMD Warp and AMD MuJoCo Warp sources and the numerical checks.
The independent BAM control/torque arithmetic check passed on AMD Instinct;
GPU physics and this robot training path remain pending. See the component
[BAM verification](../../../components/simulators/configs/bam-verification.json).

Its source-built Warp is 1.13.0+amd0; Microduck's native lock pins 1.12.0.
The explicit resolver override selects this ROCm backend. It must be validated
before claiming that the official training stack works on AMD.

```bash
export BAM_WORK_ROOT="$RUNTIME_ROOT/bam"
export MICRODUCK_WORK_ROOT="$RUNTIME_ROOT/microduck"
# Complete the standalone BAM build and checks first.
bash recipes/robotics/microduck/setup/build.sh
```

The BAM link requires the simulator component at a commit containing that
recipe. Runtime source checkouts, environments and output files stay outside
this repository.

## First training check

Run one bounded GPU job with the supplied walking task, 32 environments and two
PPO iterations. Confirm HIP execution, finite observations and rewards, actual
policy parameter updates and a reloadable checkpoint. This checks the training
path; it does not establish a usable gait. Then use the official exporter and
check its normalized ONNX policy before replaying it in the supplied simulator.
The exact command will be retained after validating the native CLI.

For meaningful walking evaluation, start from an upstream training checkpoint
when available and retain the official motor variant, observation contract and
domain randomization. An ONNX deployment artifact alone does not contain PPO
optimizer state for resuming training.

## Robot deployment and later evaluation

The native runtime in [Microduck](https://github.com/pollen-robotics/microduck)
loads exported ONNX policies on the robot. The official `duck-sim` path connects
its daemons to a virtual body. These are the next integration boundaries after
the independent actuator and GPU training checks. Real-robot measurements must
use the matching servo configuration and are separate from simulation results.

World-model work needs robot observations, actions and subsequent states with
matching timestamps. Driving video predictors are not a compatible Microduck
feedback environment by default.

## Licensing

Microduck RL code is Apache-2.0. Its designated mesh assets are
[CC BY-NC-SA 4.0](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md).
They are fetched with the external source and retain those terms. No meshes,
model weights or robot data are redistributed here.
