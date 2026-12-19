# Physics-Informed DeepONet for Fall Detection

This research investigates whether physics-informed neural operators can generate useful synthetic human fall trajectories and whether those trajectories can improve fall detection when real training data are scarce.

The pipeline uses center-of-mass (CoM) motion estimated from Azure Kinect skeleton recordings. Physics-informed DeepONet models forecast motion from an observed initial segment, a quality gate screens generated trajectories, and a temporal CoM Transformer classifies falls and activities of daily living (ADLs).

**Researcher:** Rakesh Suvvari · Texas State University

## Start here: model architecture and source code

| Component | Source code | Experiment documentation |
| --- | --- | --- |
| Planar physics-informed DeepONet (A10–A13 and three ADLs) | [`operator_core_mixed.py`](Mixed_ADL_Fall_DeepONet_V2/operator_core_mixed.py) | [Mixed DeepONet V2 README](Mixed_ADL_Fall_DeepONet_V2/README.md) |
| Rotation-aware DeepONet (A14) | [`operator_core.py`](Fifteen_Subject_DeepONet_A14_Rotation_Physics_5_Seeds/operator_core.py) | [A14 DeepONet README](Fifteen_Subject_DeepONet_A14_Rotation_Physics_5_Seeds/README.md) |
| Synthetic trajectory quality gate | [`gate.py`](Mixed_ADL_A14_CompletePass_Gate_V2/gate.py) | [Quality gate README](Mixed_ADL_A14_CompletePass_Gate_V2/README.md) |
| CoM Transformer fall detector | [`model.py`](CoM_Transformer_JointSubjectScarcity_V2/model.py) | [Joint subject scarcity V2 README](CoM_Transformer_JointSubjectScarcity_V2/README.md) |
| Detector windowing, masking, and evaluation | [`detector_core.py`](CoM_Transformer_JointSubjectScarcity_V2/detector_core.py) | [Joint subject scarcity V2 README](CoM_Transformer_JointSubjectScarcity_V2/README.md) |
| Detector scarcity experiment and training | [`scarcity.py`](CoM_Transformer_JointSubjectScarcity_V2/scarcity.py), [`train.py`](CoM_Transformer_JointSubjectScarcity_V2/train.py) | [Joint subject scarcity V2 findings](CoM_Transformer_JointSubjectScarcity_V2/FINDINGS.md) |

For a quick architecture review, start with the first, second, and fourth rows.

## 1. Physics-informed DeepONet

![DeepONet model architecture](DeepONet_architecture_slide.png)

The generator treats human motion as a reduced-order dynamical system. The measured CoM signals include body inclination, θ, and sagittal/body-forward CoM displacement, x, relative to the reference frame used in preparation. The first 0.40 seconds of motion supply the observed context.

- The context encoder extracts motion and effective controller features from the observed segment.
- The branch network encodes the observed motion, initial state, and auxiliary conditioning values.
- The trunk network encodes the query time, including Fourier time features.
- Branch and trunk features are combined to predict future motion at the requested times.
- Physics-informed training adds a residual loss based on the reduced-order dynamics, alongside the measured trajectory forecast loss. A zero physics-weight model provides a data-only comparison.

The planar model generates θ and x trajectories. A separate rotation-aware model generates θ, x, and unwrapped yaw for A14, where rotation is an important motion component. The models generate low-dimensional motion trajectories rather than full 32-joint skeletons.

### DeepONet experiments

| Experiment | Description |
| --- | --- |
| [Activity-specific A10–A13 physics V2](Fifteen_Subject_DeepONet_A10_A13_Activity_Specific_Physics_V2_5_Seeds/README.md) | Four fall activities; evaluates physics-informed and data-only models using activity-specific physics. Also supplies the planar source-data preparation used by the mixed experiment. |
| [Mixed ADL/Fall DeepONet V2](Mixed_ADL_Fall_DeepONet_V2/README.md) | Seven activities: A10–A13 falls, younger walking, older TUG, and sit-to-stand. Uses the inherited planar/cart-pole physics residual with V2 loss scaling and activity balancing. |
| [A14 rotation physics DeepONet](Fifteen_Subject_DeepONet_A14_Rotation_Physics_5_Seeds/README.md) | Separate rotation-aware model for A14; includes yaw and rotation physics. |

Synthetic generation uses the two best validation-ranked nonzero-physics seeds per fold from each of the mixed V2 and A14 generators. Held-out test outcomes are not used for checkpoint or synthetic seed selection.

## 2. Synthetic motion quality gate

[Mixed ADL/A14 Complete-Pass Gate V2](Mixed_ADL_A14_CompletePass_Gate_V2/README.md) screens synthetic candidates independently by activity and fold using thresholds calibrated from training data.

A candidate must meet all of the following:

1. **Boundary continuity:** pass all four boundary metrics.
2. **Trajectory shape:** pass normalized RMSE and normalized dynamic time warping (DTW).
3. **Kinematics:** pass at least five of six kinematic checks.

A14 has additional yaw review holds for detector eligibility. The gate also verifies the source partition and validates generation provenance. Passing these numerical checks establishes eligibility under the screening protocol; it does not guarantee realistic human motion.

## 3. CoM Transformer fall detector

The classifier consumes 30 Hz time series of two input features, θ and x. Its compact temporal architecture consists of a convolutional input projection, learned positional embeddings, Transformer encoder layers, masked pooling, and a binary classification head.

Each real or synthetic fall trial contributes its final 64-frame input window. Shorter trials are left-padded with zeros and accompanied by a validity mask. ADLs use overlapping windows; the latest scarcity experiment uses up to four windows per real ADL trial in training and all available windows during evaluation. Fall and non-fall decisions are evaluated on real held-out subjects.

### Detector experiments

| Experiment | Research question |
| --- | --- |
| [Real/synthetic placement ratios](Mixed_ADL_A14_CoM_Transformer_GateV2_Ratios/README.md) | How do different real-to-synthetic mixing ratios for falls and ADLs affect real test performance? |
| [Joint subject scarcity V2](CoM_Transformer_JointSubjectScarcity_V2/README.md) | Can quality-screened synthetic falls compensate for fewer subjects contributing real falls and ADLs to detector training? |

The joint subject scarcity study uses five subject tiers (10, 8, 6, 4, 2), eleven synthetic additions (0%–100% in 10-point increments), five subject folds and five detector seeds, for 1,375 runs. Synthetic additions are defined relative to the full ten-subject real fall count in each fold. The training sampler draws 30 fall windows and 30 real ADL windows per batch with replacement. Real and synthetic falls are sampled from their combined pool; there is no enforced equal real/synthetic split. The real trial pools themselves are not class-balanced.

The frozen generators learned from the original ten-subject training partition in each fold, so the scarcity study measures scarcity in **detector training**, not in generator training. Validation and test partitions remain real-only and fixed across scenarios within each fold. The study reports trial-level accuracy, precision, recall, F1, false positives and false negatives, using both a fixed 0.5 probability threshold and a threshold chosen on real validation data.

## 4. Research pipeline and experiment order

```mermaid
flowchart TD
    A[Real skeleton recordings] --> B[CoM trajectory preparation]
    B --> C[Planar DeepONet V2]
    B --> D[A14 rotation DeepONet]
    C --> E[Complete-Pass Gate V2]
    D --> E
    E --> F[CoM Transformer ratio experiments]
    B --> F
    F --> G[Joint subject scarcity V2]
    B --> G
    G --> H[Real-only validation and test evaluation]
```

For end-to-end reproduction, prepare the planar source data using the activity-specific A10–A13 experiment, train or restore the mixed V2 and aligned A14 generators, generate candidates from the selected physics models, apply the quality gate, and prepare detector trajectories before running the detector experiments. The individual experiment READMEs document their exact commands, expected inputs, configurations, outputs, and dependencies. Keep the top-level folder names unchanged, because some preparation scripts resolve sibling folders by name.

## 5. Results and interpretation

Detailed numerical results and limitations are documented in the experiment findings:

- [Mixed DeepONet V2 findings](Mixed_ADL_Fall_DeepONet_V2/FINDINGS.md)
- [A14 rotation DeepONet findings](Fifteen_Subject_DeepONet_A14_Rotation_Physics_5_Seeds/FINDINGS.md)
- [Quality gate V2 findings](Mixed_ADL_A14_CompletePass_Gate_V2/FINDINGS.md)
- [Detector ratio experiment findings](Mixed_ADL_A14_CoM_Transformer_GateV2_Ratios/FINDINGS.md)
- [Joint subject scarcity V2 findings](CoM_Transformer_JointSubjectScarcity_V2/FINDINGS.md)

Physics-informed forecast benefits vary by activity. Downstream detector experiments show that synthetic augmentation can raise fall recall while also increasing false-positive ADL classifications. The current scarcity results do not establish a consistent F1 improvement over real-only training: the exploratory two-subject, 20% addition improves mean F1 relative to its own validation-threshold baseline, but improvement varies across folds. See the findings for the threshold values, actual test counts, and full comparisons.

## 6. Data and reproducibility

The activity labels are described in [Activity_Types.md](Activity_Types.md). Subject metadata are used during anthropometric CoM preparation; the detector itself consumes θ and x rather than demographic features.

This repository is intended for source-code and methodology review. Reproducing the experiments requires access to the original SmartFallMM skeleton recordings, the experiment-specific source data, prepared trajectory arrays, and generator checkpoints/results as documented in the individual READMEs. Some of these artifacts may not be distributed with the code. Consult the respective data access and sharing permissions before obtaining or redistributing subject data.

The implementations use Python, PyTorch, NumPy, and experiment-specific dependencies listed in their requirements files. The training scripts were designed for a GPU environment; the quality gate and most data preparation and comparison stages can run on CPU. Use the per-experiment instructions to configure the environment and run each stage.
