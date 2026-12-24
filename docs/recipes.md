# Setup and execution

Clone with submodules and keep their recorded commits. Fetch native policy and
world-model sources using the corresponding component recipes. Fetch LIBERO
at `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`, the revision pinned by the selected
OpenPI example. Do not replace the supplied tasks or initial states.

## Local storage and environments

Set storage and interpreter variables in your shell or an ignored local file:

```bash
export WORK_ROOT=/path/to/spikes/feedback-smoke
export MODELS_ROOT=/path/to/models
export DATA_ROOT=/path/to/data
export POLICY_SOURCE="$WORK_ROOT/sources/openvla"
export LIBERO_SOURCE="$WORK_ROOT/sources/libero"
export POLICY_PYTHON=/path/to/isolated-policy-env/bin/python
export SIMULATOR_PYTHON=/path/to/isolated-libero-env/bin/python
export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export OUTPUT_ROOT="$WORK_ROOT/results/$RUN_ID"
mkdir -p "$WORK_ROOT" "$OUTPUT_ROOT"
```

Use the component's reviewed policy packages. The CPU LIBERO interpreter uses Python 3.10 and TensorFlow 2.15 for native image
preprocessing. The LIBERO integration adds
`robosuite==1.4.1`, `mujoco==2.3.7`, `bddl==1.0.1`, `future==1.0.0`,
`numpy==1.26.4`, `opencv-python==4.10.0.84`, `PyOpenGL`, `gym`, `easydict`,
`cloudpickle` and ImageIO. NumPy 1.26 is required with the OpenVLA TensorFlow
2.15 preprocessing stack; an unpinned OpenCV install can otherwise select
NumPy 2. Keep this integration environment separate from the component's
existing serving and training environments.

Install an OSMesa provider in an isolated rendering environment. The local
check uses Mesa 25.0; set `RENDER_LIB_DIR` to that environment's library directory.
No shared driver or host Python changes are required.

```bash
export RENDER_LIB_DIR=/path/to/isolated-render-env/lib
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export GALLIUM_DRIVER=llvmpipe
export LIBERO_CONFIG_PATH="$WORK_ROOT/config/libero"
```

Initialize LIBERO's configuration under this local path and probe its native task:

```bash
LD_LIBRARY_PATH="$RENDER_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
"$SIMULATOR_PYTHON" tools/prepare_libero_config.py --source "$LIBERO_SOURCE" \
  --work-root "$WORK_ROOT" --data-root "$DATA_ROOT/libero" --probe
```

The helper writes machine-specific YAML to runtime storage. The preflight must
load initial state zero and return a real 256×256 RGB observation before starting
a policy GPU check.

## OpenVLA + LIBERO

Select a checkpoint with LIBERO-spatial action statistics and its processor.
The execution check uses the full merged checkpoint from the earlier native
three-update LIBERO adaptation. It is not a released task-success baseline.
The component's fine-tuning recipe creates this artifact. A different checkpoint
needs its own validation.

```bash
export CHECKPOINT=/path/to/compatible-openvla-checkpoint
python3 tools/run_feedback.py --scenario openvla-libero \
  --policy-python "$POLICY_PYTHON" --simulator-python "$SIMULATOR_PYTHON" \
  --policy-source "$POLICY_SOURCE" --libero-source "$LIBERO_SOURCE" \
  --checkpoint "$CHECKPOINT" --work-root "$WORK_ROOT" \
  --output "$OUTPUT_ROOT/openvla-libero"
```

The runner starts the native HTTP policy service and the CPU rendering client
in separate processes. It keeps graphics loader paths out of the policy process,
selects an available loopback port and stops the service after the bounded run.

The adapter loads the native Hugging Face checkpoint implementation and uses
the publisher image preprocessing, action unnormalization and gripper conversion.
Selected helper function bodies are executed unchanged without the unrelated
training-dataset imports in the package initializer. It appends the required end token and matching attention-mask entry
before native action prediction, as in the reviewed component workaround.
It requires GPU generation, finite actions, changed environment state and at
least two distinct images actually supplied to the policy across three steps.

## pi0.5 + LIBERO

Use separate policy and simulator interpreters when their Python packages differ.
The native OpenPI policy service runs on loopback. The client follows the provided
LIBERO camera/state preparation and five-action execution queue before replanning.
The smoke performs three replans and fifteen environment steps.

```bash
export OPENPI_SOURCE="$WORK_ROOT/sources/openpi"
export OPENPI_DATA_HOME="$MODELS_ROOT/openpi"
export CHECKPOINT=/path/to/pi05-libero-checkpoint
python3 tools/run_feedback.py --scenario pi05-libero \
  --policy-python "$POLICY_PYTHON" --simulator-python "$SIMULATOR_PYTHON" \
  --policy-source "$OPENPI_SOURCE" --libero-source "$LIBERO_SOURCE" \
  --checkpoint "$CHECKPOINT" --work-root "$WORK_ROOT" \
  --output "$OUTPUT_ROOT/pi05-libero"
```

This uses the native OpenPI WebSocket service. The runner stops it after the
client finishes. The test uses three-update adaptation weights, ten denoising
steps and a ten-action horizon, executing the first five actions before feedback.
The client imports `tyro==0.9.35`, `websockets==15.0.1` and `msgpack==1.1.0`.

## MILE actor + RSSM

Prepare the pinned MILE source, its released checkpoint and publisher demo GIF
using the world-model component. The working root needs `sources/mile`,
`models/mile/mile.ckpt`, `inputs/mile_driving_in_imagination.gif` and `outputs`.
Use links to persistent model/data directories instead of copying payloads.

```bash
"$POLICY_PYTHON" recipes/driving/mile-rssm/evaluation/mile_native_loop.py \
  --work-root "$WORK_ROOT" --project "$PWD"
```

The audit checks six native actor-to-dynamics transitions and exact latent
feedback into each next decision. A controlled steering intervention keeps the
initial latent state and random noise fixed and checks a changed predicted
latent state. Initial RGB context is a repeated publisher demo image, with
diagnostic vehicle values and nominal camera geometry. It does not evaluate
physical driving, CARLA interaction or task quality.
