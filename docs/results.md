# Feedback smoke results

All three checks passed on AMD Instinct with one visible GPU. Policy inference
and MILE latent transitions ran through ROCm. LIBERO physics and OSMesa rendering
ran on CPU. These bounded checks did not measure throughput or task-success rates.

| Pair | Result | Observed feedback |
|---|---|---|
| OpenVLA + LIBERO | SMOKE_PASS | Three GPU action generations, seven action tokens each, three distinct policy images and changed environment state |
| pi0.5 + LIBERO | SMOKE_PASS | Three GPU replans, fifteen environment steps and three distinct camera/state requests |
| MILE actor + RSSM | SMOKE_PASS | Six native GPU latent transitions and exact feedback into the next actor call |

The accepted results and adapter hashes are recorded in
[reviewed-smokes.json](../configs/reviewed-smokes.json). The two simulator cases
were rerun through the public [runner](../tools/run_feedback.py), which stopped
each local policy service after its client finished. Strict checkpoint loading
passed for both policies. Deployment settings and raw logs remain local.

## OpenVLA + LIBERO

The supplied `libero_spatial` task zero starts from initial state zero. After ten
settling steps, the policy makes three decisions using fresh 224-pixel inputs.
The full merged checkpoint comes from a three-update native LIBERO adaptation;
this short adaptation does not establish task competence. Generation uses BF16,
eager attention and the `libero_spatial_no_noops` action statistics.

All generated actions were finite. The maximum absolute state changes after each
action were 0.000655905, 0.000912246 and 0.001248446. Three distinct images reached
the policy. The task had not terminated at the end of this short rollout.

| Initial observation | After three policy actions |
|---|---|
| ![OpenVLA initial LIBERO observation](../assets/openvla-libero-start.png) | ![OpenVLA final LIBERO observation](../assets/openvla-libero-end.png) |

## pi0.5 + LIBERO

The native OpenPI client uses both cameras and robot state for the same supplied
task and initial state. Each replan produces a 10-by-7 action chunk with ten
denoising steps; the client executes its first five actions. Three replans
therefore produce fifteen environment steps after ten settling steps. The
checkpoint also comes from a three-update native adaptation.

All actions and observed states were finite. The largest absolute state change
was 0.0101183975, and all three feedback requests differed. The task had not
terminated when the bounded check ended.

| Initial observation | After fifteen environment steps |
|---|---|
| ![pi0.5 initial LIBERO observation](../assets/pi05-libero-start.png) | ![pi0.5 final LIBERO observation](../assets/pi05-libero-end.png) |

## MILE actor + RSSM

The native actor feeds its action into `RSSM.imagine_step`; the returned latent
state becomes the actor's next input. All six transitions passed exact feedback
and finite GPU action/state checks. With the same initial latent and random
noise, changing steering from -0.5 to +0.5 produced a maximum absolute latent
difference of 25.1751633.

The initial context repeats a publisher demo image and uses diagnostic vehicle
values with nominal camera geometry. The captures below are the model's decoded
bird's-eye predictions. They show learned imagination, without physical CARLA
interaction or a driving-quality assessment.

| Predicted state 1 | Predicted state 6 |
|---|---|
| ![MILE first predicted BEV](../assets/mile-bev-00.png) | ![MILE sixth predicted BEV](../assets/mile-bev-05.png) |

## Repeating the checks

[Setup and execution](recipes.md) lists source revisions, interpreter separation,
package compatibility and commands. The [scenario registry](../configs/scenarios.json)
fixes tasks and rollout lengths. The accepted record contains seeds, precision,
action settings and validation evidence. Weights, native source checkouts and
runtime configuration are acquired separately under their own terms.
