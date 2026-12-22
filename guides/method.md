# How Pyramid turns recordings into training examples

A camera can show a hand reaching into a drawer. A pose stream can quantify how far a gripper moved. A tactile signal can establish contact. Each supports a different claim. Pyramid gives those claims a common timeline and retains the evidence needed to decide which ones belong in a training set.

This guide describes the pipeline and an exploratory run on [six source datasets](data-sources.md). The [offline demo](quickstart.md) exercises the pipeline with generated inputs. Its counts will differ from the study below.

## One episode, four input profiles

Each adapter returns an [episode](../pyramid/model.py) with a source identity, timestamps, sampling rate, task, available signals, cameras and metadata. [Storage](../pyramid/storage.py) writes a LeRobot v3-style directory per episode with Parquet data and indices, source metadata, optional MP4 streams and checksums. Profiles retain different signal schemas. Video-only episodes have no action columns.

[Quality checks](../pyramid/checks.py) read the serialized data back, verify integrity and inspect frame timing. When video is available, the checker decodes the full stream and tests timestamps, drift, blackouts and frozen frames. Additional checks depend on what was recorded.

| Profile | What Pyramid preserves | What can hold an episode back |
| --- | --- | --- |
| Egocentric video | Images, clock and available task text | Missing frames, decode errors or loss of synchronization |
| UMI | Hand poses, gripper channels, masks and action semantics | Unverified basis, invalid rotations, pose jumps or a mismatch between an absolute target and the next state |
| Simulation | Joint states and commands, gripper and available cameras | Inconsistent dimensions, long command freezes, joint jumps or readings outside a declared range |
| Real robot | Device-specific joints, units and available camera streams | The same joint checks, including missing evidence for units |

Only `pass` enters the default usable manifest. `review` and `fail` remain traceable. A pass indicates that the implemented checks found no blocking issue. It says nothing about task success.

### A common UMI frame

For supported bimanual HiFi and Hy recordings, let $C$ contain the canonical tool axes expressed in the source tool frame. Let $(p_0,R_0)$ be the first valid right-hand pose after the local basis change. [The transform](../pyramid/frames.py) applies to both hands and their valid absolute targets.

$$
p_{e}=R_0^\top(p-p_0), \qquad R_{e}=R_0^\top R C.
$$

Positions use metres and quaternions use `xyzw`. The stored basis, anchor and inverse transform allow a round trip. The checker requires errors below 10 micrometres and 0.001 degrees. Recording points can still differ across devices. A common episode frame does not establish shared world calibration. Sources with uncertain axes or independently anchored hands retain their original geometry for review.

## Two levels of automatic annotation

The [annotation driver](../pyramid/annotation/driver.py) runs without manual fine labeling. It keeps a record of proposals, evidence frames, checks and rejected fields. Here, publishing a field means admitting it to a local training manifest.

```mermaid
flowchart TD
    A[Episode and source QA] --> B[Time-aligned events]
    B --> C[Motion windows]
    C --> D[Measurements from observed state]
    C --> E[Visual subtask proposal]
    E --> F[Check goal and outcome]
    F -->|Supported goal| G[Motion CoT within parent interval]
    G --> H[Check visible actions and direction]
    D --> I[Field-level checks]
    H --> I
    F --> I
    J[Tactile or simulator events] --> I
    I --> K[Separate supervision manifests]
    I --> L[Withheld fields and diagnostics]
```

1. **Find boundaries.** Fuse changes in motion and gripper state, optical flow, optional VAGA action boundaries and available contact events. Preserve validity breaks. A window $[a,b)$ covers transitions from state $a$ through state $b$, requiring $b-a+1$ states. Compute displacement, rotation and gripper change from observations.
2. **Describe a subtask.** A vision-language model examines ordered frames and proposes the local goal, object, completion criterion and outcome. A separate visual request checks the goal and outcome. The goal may survive with an unknown outcome.
3. **Describe Motion CoT.** Within a supported parent interval, the model describes the initial relation, each hand's action, coordination and intended change. This is structured supervision. The [verifier](../pyramid/annotation/quality.py) checks temporal containment, endpoint evidence, visibility and consistency with measured motion. Conflicts trigger bounded retries or suppression of the disputed fields.
4. **Export by evidence.** Valid numeric measurements can survive missing video. Video-only episodes can contribute verified semantics. Only successful verified goals yield goal images. Contact labels require valid tactile or simulator events. Masks, gripper closure and inferred grasps stay in a separate diagnostic stream.

The [offline configuration](../configs/offline.json) omits semantic generation. The study used Qwen3-VL-4B-Instruct for proposals and Qwen3-VL-8B-Instruct for verification. These models may share errors. No manual reference labels were used to estimate semantic accuracy.

## Discrete labels and trajectory coverage

[Instruction rules](../pyramid/analysis_tags.py) retain multiple Chinese or English phrase matches and use the first match as the primary category. A named object can be a container or tool. Action direction, bimanual activity and gripper change come from measurements. Verified visual actions remain a separate evidence type.

[Trajectory features](../pyramid/analysis_trajectory.py) summarize position, velocity, rotation, path speed and turning rate in 16 time bins, plus nine global statistics. The 361-dimensional vectors are robustly scaled and clustered using k-means++ initialization. Scaling, cluster centres and the two-dimensional PCA display are fit on training episodes only. Nearest-neighbour checks use the full feature space.

## A sampling experiment

The [proxy task](../pyramid/analysis_proxy.py) predicts the next window's two 3D hand displacements from the current displacements and duration. It uses a 7-input, 16-unit tanh network with six outputs. The loss is mean squared error across pairs and axes in cm². Only aligned UMI episodes with continuous bimanual measurements and actions qualify. Each example consists of two adjacent windows in the same episode.

After 40 uniform warm-up steps, compute the gradient of each training episode's mean loss at the shared parameters. Let $a_e$ be its cosine with the validation gradient. A negative cosine indicates local disagreement. It never triggers automatic deletion. Undefined cosines receive neutral weight.

Episode $e$ has $n_e$ valid pairs among $N$ training pairs. Let $s_e$ and $c_e$ be the training-pair shares of its primary skill and cluster. Choose a multiplier $m_e$ from the table below. Normalize $(n_e/N)m_e$, cap each episode at three times its baseline mass and redistribute the excess proportionally. Draw uniformly within each selected episode.

| Recipe | Multiplier | Validation MSE | Five runs, mean ± SD | Held-out MSE |
| --- | --- | ---: | ---: | ---: |
| Uniform pairs | $1$ | 35.1548 | 34.995 ± 0.149 | 35.4241 |
| Coverage | $(s_e c_e)^{-1/4}$ | 35.0126 | 34.914 ± 0.106 | — |
| Gradient | $\exp(1.25a_e)$ | 34.9523 | 34.868 ± 0.124 | — |
| Combined | $(s_e c_e)^{-1/4}\exp(1.25a_e)$ | 34.8895 | 34.794 ± 0.062 | 35.4429 |

At seed 42, all recipes start from the same warm-up weights with fresh Adam state. Each uses 200 updates of 128 pairs, learning rate 0.01 and shared random quantiles. Final validation loss selects the candidate for comparison against uniform sampling on the test set. Dashes indicate unevaluated recipes. Five runs vary initialization and sampling with fixed splits and probabilities.

## What the run established

- **Conversion and QA.** Of 1,141 episodes and 486,731 frames, 1,132 episodes passed source checks. Another nine stayed under review.
- **Annotation.** A total of 1,131 episodes had at least one publishable field. The run yielded 26,271 measured windows. Eight episodes had video evidence available. Only two passed semantic verification, producing two subtasks, three Motion CoT records and two goal-image records. No sensor contacts were published.
- **Coverage.** Instructions matched 20 skill and 47 object categories. The 1,130 eligible UMI episodes formed 12 trajectory clusters and 25,141 adjacent pairs. Of 904 training episodes, 22 had a negative gradient cosine.
- **Splits.** Grouping by source identity gave 20,103 training pairs, 2,604 validation pairs in 113 episodes and 2,434 test pairs in 113 episodes. Validation and test contained only HiFi. Of 101 similar mutual-neighbour pairs, 38 crossed splits. These are leads for investigating overlap.

**The combined recipe won four of five validation runs. Its test error was slightly higher than uniform sampling.** Validation influenced the gradients and selection. The study provides no evidence of improved held-out performance, cross-device transfer or robot success. The gradients describe a small offline motion predictor. Testing a vision-language-action policy would require a separate policy experiment and fresh evaluation data.
