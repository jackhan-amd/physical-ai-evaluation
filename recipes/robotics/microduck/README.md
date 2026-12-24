# Microduck walking on ROCm

The supplied `Mjlab-Velocity-Flat-MicroDuck` task completed a bounded PPO training
check on AMD Instinct. The actor parameters changed, losses and model tensors
were finite, and the official exporter reloaded the checkpoint and produced a
normalized ONNX policy. This checks execution and artifact integrity; it does
not establish a usable gait or real-robot transfer.

## Software and sources

[Microduck RL](https://github.com/pollen-robotics/microduck_rl) uses mjlab and
MuJoCo Warp for PPO control. Exact source is in [sources.json](sources.json).
Use Python 3.12, ROCm 7.2.1 and Torch 2.9.1. The
[resolved package versions](configs/software.json) and
[reviewed result](../../../configs/microduck-verification.json) describe this check.
The runtime uses host Python and the ROCm SDK; no container was used.

The [BAM component recipe](../../../components/simulators/recipes/bam/README.md)
provides pinned AMD Warp/MuJoCo Warp sources and the declared compatibility
patches. It retains BAM's Microduck branch and mjlab 1.3.0. The separate current
BAM actuator suite is reviewed independently. The source-built Warp version is
1.13.0+amd0, selected explicitly instead of Microduck's upstream 1.12.0 pin.

```bash
export BAM_WORK_ROOT="$RUNTIME_ROOT/bam"
export MICRODUCK_WORK_ROOT="$RUNTIME_ROOT/microduck"
# Complete the component's ROCm build, patches and shell runtime exports first.
bash recipes/robotics/microduck/setup/build.sh
export MICRODUCK_SOURCE="$MICRODUCK_WORK_ROOT/sources/microduck_rl"
export BAM_PYTHON="$BAM_WORK_ROOT/env/bin/python"
export WP_HIP_GRAPH_ENABLE=1
export WANDB_MODE=disabled
```

Keep the C++ and ROCm runtime library exports from the BAM recipe in the shell
used for the following commands. Source checkouts, environments, weights and
raw results stay in the configured runtime and model directories.

## Workload and parameters

The check used 32 environments, two PPO iterations and seed 42. Each iteration
collects 24 control steps per environment. Physics dt is 0.005 s with decimation
four. Native rewards, domain randomization and actuator configuration were
retained. The [agent](configs/agent.yaml) and [environment](configs/env.yaml)
configuration snapshots include the effective values and inactive viewer options.
They are review snapshots; source construction remains in the pinned publisher
project.

The actual actor contract is 65 observations to 15 actions, with 80 critic
observations. This source includes the mouth servo. Older documentation's
61-to-14 contract is not the contract measured here. Do not reshape this export
for a robot running a different policy interface.

## Run the native training check

Allocate one AMD GPU and run from a writable runtime directory. The
[launcher](training/run_rocm.py) selects rocBLAS through Torch's retained
`cublas` API name on HIP, then invokes the native entry point. The default BLAS
path spent several minutes in its first Linear call during diagnosis; this
result uses explicit rocBLAS and makes no default-backend performance claim.

```bash
export PROJECT_ROOT="$PWD"
export RUN_ROOT="$RUNTIME_ROOT/microduck-run"
mkdir -p "$RUN_ROOT"
cd "$RUN_ROOT"
"$BAM_PYTHON" "$PROJECT_ROOT/recipes/robotics/microduck/training/run_rocm.py" \
  "$BAM_WORK_ROOT/env/bin/train" Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 32 --agent.max-iterations 2 --agent.logger tensorboard \
  --agent.save-interval 1 --agent.experiment-name microduck-rocm-smoke \
  --agent.run-name bounded
```

The native default GPU selection is `[0]`. Keep only the allocated GPU visible.
The two checkpoints are saved under `logs/rsl_rl/microduck-rocm-smoke/<run>/`.

## Check, preserve and export the checkpoint

Set `CHECKPOINT_RUN` to that native run directory. Copy useful artifacts into
persistent model storage before clearing temporary runtime files.

```bash
export MODEL_DIR="$MODELS_ROOT/microduck/instinct-smoke"
mkdir -p "$MODEL_DIR"
cp "$CHECKPOINT_RUN/model_1.pt" "$MODEL_DIR/checkpoint.pt"
cp -r "$CHECKPOINT_RUN/params" "$MODEL_DIR/"
"$BAM_PYTHON" "$PROJECT_ROOT/recipes/robotics/microduck/training/run_rocm.py" \
  "$MICRODUCK_SOURCE/scripts/export.py" Mjlab-Velocity-Flat-MicroDuck \
  --checkpoint-file "$MODEL_DIR/checkpoint.pt" --onnx-file "$MODEL_DIR/policy.onnx" \
  --num-envs 1 --device cuda:0
"$BAM_PYTHON" "$PROJECT_ROOT/recipes/robotics/microduck/evaluation/verify.py" \
  --before "$CHECKPOINT_RUN/model_0.pt" --after "$CHECKPOINT_RUN/model_1.pt" \
  --onnx "$MODEL_DIR/policy.onnx" --output "$MODEL_DIR/verification.json"
```

The official export includes observation normalization. Its synthetic CPU ONNX
reference produced a finite `[1,15]` output from `[1,65]`; this is a deployment
sanity check. Eight actor weight/bias tensors changed between the checkpoints.
An ONNX file alone does not contain the optimizer state needed to resume PPO.

## Deployment boundary and licensing

The runtime in [Microduck](https://github.com/pollen-robotics/microduck) loads
exported policies on the robot. Its native `duck-sim` path and real-robot
telemetry checks remain separate work. Confirm the robot's policy interface
and matching servo configuration before deployment. Driving video predictors
are not a compatible Microduck feedback environment by default.

Microduck RL code is Apache-2.0. Its designated mesh assets retain
[CC BY-NC-SA 4.0](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md)
terms in the external source. No meshes, weights or robot data are redistributed
here. The configuration snapshots come from the pinned native task.
