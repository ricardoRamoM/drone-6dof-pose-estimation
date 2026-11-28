# Drone 6-DoF Pose Estimation

Deep learning-based visual estimation of 6-DoF drone pose from images, including dataset preparation, visual pose reconstruction, model training, evaluation, and comparison of neural network architectures.

---

## 1. Project Overview

This project focuses on estimating the 6-DoF pose of a drone from a single image using deep learning.

The pose consists of:

* **Position:** x, y, z
* **Orientation:** represented internally using a quaternion qx, qy, qz, qw

Although a 6-DoF pose has six degrees of freedom, quaternion orientation requires four numerical values because of the unit-norm constraint.

For interpretation and visualization, the predicted quaternion can be converted to Euler angles:

* Roll
* Pitch
* Yaw

The main objective is to develop and evaluate a neural-network-based visual pose estimation pipeline for indoor environments.

The final inference system is intended to estimate pose from visual information **without requiring drone odometry or external positioning information during inference**.

Odometry and other external positioning systems may instead be used during dataset generation and validation as reference measurements.

---

## 2. Project Objectives

The project aims to:

1. Develop a visual 6-DoF pose estimation pipeline using deep learning.
2. Generate an image dataset with estimated camera poses using COLMAP.
3. Assess the quality and consistency of the reconstructed camera poses
   before using them as training labels.
4. Implement a ResNet-18 baseline for image-based position and orientation
   regression using PyTorch.
5. Evaluate pose estimation performance using position and rotation-aware
   orientation metrics.
6. Analyze the influence of dataset quality, visual coverage, and
   computational constraints on model performance.
7. Evaluate additional neural network architectures if project progress
   allows.
8. Test the trained model on previously unseen image sequences and
   investigate its integration with ROS and the Parrot Bebop 2.
9. Document the methodology, experimental results, and limitations
   of the proposed system.

An additional experiment may investigate the use of images captured
with a separate webcam, provided that the primary dataset and baseline
model have been completed.
---

## 3. Project Timeline

**Project period:** September 1 – November 27, 2026

**Current date:** October 7, 2026

The project experienced slower-than-planned progress during September. Therefore, the remaining schedule prioritizes a **functional end-to-end system** over unnecessary additional technologies.

The main strategy is to begin work on the real dataset and pose-generation problem as early as possible, while continuing short practical machine-learning experiments in parallel.

### Main milestones

| Target date  | Milestone                                                                        |
| ------------ | -------------------------------------------------------------------------------- |
| Oct 7–9      | Practical PyTorch/MNIST experiment + initial COLMAP test                         |
| Oct 9–12     | Define dataset methodology + first Parrot Bebop 2 data acquisition               |
| Oct 12–16    | Image processing, pose synchronization, COLMAP evaluation and first real dataset |
| Oct 12–23    | CNN/regression experiments + first ResNet-18 implementation                      |
| Oct 23–30    | First real 6-DoF training and quantitative results                               |
| Oct 30–Nov 6 | Dataset/model improvements and first functional pose-estimation pipeline         |
| Nov 6–13     | Model comparison and performance improvements                                    |
| Nov 9–20     | ROS + Parrot Bebop 2 integration                                                 |
| Nov 16–23    | Final validation, metrics and visualizations                                     |
| Nov 23–27    | Final documentation, repository cleanup and project conclusions                  |

Weekends are not part of the planned schedule and are treated as additional buffer time.

---

## 4. Development Strategy

Because the theoretical foundations of machine learning are already familiar, the learning phase focuses primarily on **practical implementation**.

The strategy is:

```text
Brief concept review
        ↓
Implement in PyTorch
        ↓
Run experiment
        ↓
Modify parameters
        ↓
Deliberately break the model
        ↓
Analyze results
        ↓
Document what happened
        ↓
Apply the concept to the real project
```

The goal is not to reproduce tutorials without understanding them.

Learning experiments are intentionally kept short and are used to develop the components required by the final system.

At the same time, real project uncertainties are investigated early rather than postponing the real dataset until the end of the learning phase.

---

## 5. Practical Learning Path

The practical learning path is:

```text
MNIST
  ↓
Basic neural network
  ↓
Training / validation / loss
  ↓
Controlled experiments
  ↓
CNN
  ↓
Neural-network regression
  ↓
ResNet-18
  ↓
Real image + pose dataset
  ↓
6-DoF pose regression
```

The learning path is executed in parallel with the development of the real dataset.

The objective is to avoid spending excessive time on isolated tutorials before testing the complete project pipeline.

---

## 6. Overall Methodology

The current methodology is:

```text
                 Parrot Bebop 2
                       │
             ┌─────────┴─────────┐
             │                   │
          Camera              Odometry
             │                   │
             ▼                   ▼
          Images         Reference pose
             │
             │
             ▼
           COLMAP
             │
             ▼
     Visual camera poses
             │
             └──────────┐
                        ▼
              Pose comparison /
                 validation
                        │
                        ▼
                 6-DoF dataset
                        │
                        ▼
                  ResNet-18
                        │
                        ▼
                 Regression head
                        │
                        ▼
             [x,y,z,qx,qy,qz,qw]
                        │
                        ▼
              Visual pose estimate
                        │
                        ▼
          Inference without odometry
```

The Parrot Bebop 2 is currently the primary platform because its camera and odometry allow the visual pose-estimation system to be quantitatively evaluated.

The DJI Mini 3 Pro may be used for additional visual reconstruction experiments and, later, as a possible generalization test because it does not provide the same type of accessible odometry reference.

---

## 7. Pose Reference and Ground Truth Strategy

The term **ground truth** refers to the best available reference for the actual drone/camera pose during data acquisition.

For the initial project stage, the following hierarchy will be used:

### Primary development reference

**Parrot Bebop 2 odometry**

The Bebop's odometry will be recorded together with the camera data and used as a practical reference for evaluating the visual pose-estimation pipeline.

The odometry is **not the final solution**.

The final neural network is intended to estimate pose from visual input without requiring odometry during inference.

### Visual pose reconstruction

**COLMAP**

COLMAP will be evaluated as a method for estimating camera poses from image sequences.

COLMAP results will not automatically be considered perfect ground truth. They will be treated as **visual pose estimates/reference data** and compared against the Bebop odometry.

### Optional higher-precision reference

**Vicon**

The INAOE Vicon system may be considered later as an additional high-precision validation method if necessary.

It is not currently a priority because the main objective is to establish a complete visual pose-estimation pipeline within the remaining project time.

---

## 8. Dataset Strategy

The first real dataset will be generated using the **Parrot Bebop 2**.

The camera images will be associated with pose information obtained from the available reference systems.

The intended data format is:

```text
image_id
timestamp
x
y
z
qx
qy
qz
qw
```

Before constructing the final dataset, the following must be defined:

* Camera used for image acquisition
* Camera intrinsics
* Coordinate system
* Position reference frame
* Orientation convention
* Camera-to-drone transformation
* Pose reference method
* Image/pose synchronization
* Training/validation/test split

### Data acquisition strategy

The initial controlled dataset will vary:

* Drone position
* Height
* Yaw
* Camera pitch
* Indoor viewpoints
* Trajectory

Initially, roll will be kept relatively controlled to simplify the first dataset.

The dataset will later be expanded with additional orientations and environmental variation if required.

Training, validation and test data should preferably be separated by **flight or sequence**, rather than by randomly splitting adjacent video frames.

This reduces data leakage caused by nearly identical consecutive frames.

---

## 9. COLMAP Evaluation

COLMAP will be evaluated as the first visual reconstruction method for generating camera-pose estimates from image sequences.

The initial workflow is:

```text
Video
  ↓
Frame extraction
  ↓
Image sequence
  ↓
COLMAP
  ↓
Feature matching
  ↓
Structure-from-Motion
  ↓
Camera poses
  ↓
Trajectory analysis
```

The first test will use existing DJI Mini 3 Pro videos to determine whether the image sequences can be successfully reconstructed.

After the initial test, COLMAP will be applied to Parrot Bebop 2 image sequences.

The resulting visual poses will be compared against Bebop odometry.

Important considerations include:

* COLMAP's reconstruction coordinate frame
* Scale ambiguity
* Camera-to-drone transformation
* Timestamp synchronization
* Pose convention
* Trajectory alignment

The goal is not to assume that COLMAP is automatically ground truth, but to determine whether it provides sufficiently useful visual pose information for the dataset-generation methodology.

If COLMAP proves inadequate, alternative visual reconstruction or SLAM methods may be considered later.

---

## 10. Target Model Architecture

The initial model will use a convolutional neural network as a visual feature extractor followed by a regression head.

The conceptual architecture is:

```text
                 Image
                   │
                   ▼
              ResNet-18
                   │
                   ▼
             Visual features
                   │
             Regression head
                   │
          ┌────────┴────────┐
          ▼                 ▼
       Position         Orientation
       x, y, z          qx,qy,qz,qw
```

The intended final output is:

```text
[x, y, z, qx, qy, qz, qw]
```

This contains seven numerical values representing six degrees of freedom.

The quaternion will be normalized and used internally for orientation.

Euler angles will be obtained from the quaternion when needed for visualization, analysis, or interfaces that require roll, pitch and yaw.

### Candidate architectures

The primary baseline is:

* ResNet-18

If project progress and computational resources allow, additional models may be evaluated:

* ResNet-34
* EfficientNet-B0

The first priority is a reliable ResNet-18 baseline rather than implementing multiple architectures before the complete pipeline works.

---

## 11. Development Environment

### Local development machine

Current development laptop:

* HP Pavilion 15-cw1xxx
* AMD Ryzen 5 3500U
* 24 GB RAM
* AMD Radeon Vega 8
* No NVIDIA GPU

The laptop will primarily be used for:

* Development
* Dataset preparation
* Small experiments
* Debugging
* Initial training
* Evaluation
* Visualization

Heavier training may be performed using Google Colab or an available NVIDIA GPU at the university/INAOE.

### Operating system

* Ubuntu 24.04 LTS
* Python 3.12.3

### Main Python libraries

* PyTorch
* torchvision
* NumPy
* OpenCV
* pandas
* matplotlib
* scikit-learn
* tqdm
* Pillow

Dependencies are listed in `requirements.txt`.

---

## 12. Python Virtual Environment

The project uses a Python virtual environment named `.venv`.

The `.venv` directory is intentionally not tracked by Git.

### Activate the environment

After opening a new terminal or restarting the computer:

```bash
cd ~/drone-6dof-pose-estimation

source .venv/bin/activate
```

After activation, the terminal should show something similar to:

```text
(.venv) ricardo@ricardo-HP-Pavilion-Laptop-15-cw1xxx:~/drone-6dof-pose-estimation$
```

### Verify the environment

```bash
which python
python --version
```

Expected result:

```text
/home/ricardo/drone-6dof-pose-estimation/.venv/bin/python
Python 3.12.3
```

It is also useful to verify PyTorch:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Deactivate the environment

```bash
deactivate
```

Deactivating the environment does **not** delete it.

The environment can be activated again the next time the project is opened.

---

## 13. Initial Environment Verification

The local Python environment has been successfully configured.

The following libraries have been installed and tested:

* PyTorch
* torchvision
* NumPy
* OpenCV
* pandas
* matplotlib
* scikit-learn
* tqdm
* Pillow

A basic ResNet-18 forward pass has been successfully executed locally.

### Local environment

```text
PyTorch: 2.14.1+cu130
Device: CPU
CUDA available: False
```

The local laptop does not have an NVIDIA CUDA-compatible GPU. The AMD Vega 8 graphics processor is therefore not being used for CUDA acceleration.

This is not a problem for development and small experiments.

---

## 14. Local ResNet-18 Verification

A basic ResNet-18 model was successfully created and executed locally.

Test input:

```text
torch.Size([1, 3, 224, 224])
```

Standard ResNet-18 output:

```text
torch.Size([1, 1000])
```

This confirmed that PyTorch and torchvision are correctly installed and that the model can execute locally.

---

## 15. Neural Network Training Verification

A modified ResNet-18 regression model was tested with:

```text
Input:
[1, 3, 224, 224]

Output:
[1, 6]
```

The model was successfully tested through the complete basic training cycle:

```text
Input image
     ↓
Forward pass
     ↓
Prediction
     ↓
Loss calculation
     ↓
Backpropagation
     ↓
Gradient calculation
     ↓
Weight update
```

Observed results included:

```text
Loss: 2.1600475311279297
Gradient calculation: True
Weights updated: True
```

This confirms that the local environment is capable of performing not only inference but also the fundamental training operations required for the project.

### Important clarification

The six-output experiment was a **technical verification of the regression/training pipeline**.

It does **not** yet represent the final 6-DoF pose representation.

The planned final pose representation is:

```text
Position:
x, y, z

Orientation:
qx, qy, qz, qw
```

Therefore, the intended final regression output is:

```text
[x, y, z, qx, qy, qz, qw]
```

The exact loss function and normalization strategy for this representation will be defined during the real 6-DoF regression stage.

---

## 16. Local Laptop vs Google Colab

The basic ResNet-18 regression/training experiment has been successfully tested in both environments.

| Test                 | Laptop | Google Colab |
| -------------------- | -----: | -----------: |
| PyTorch              |      ✓ |            ✓ |
| torchvision          |      ✓ |            ✓ |
| ResNet-18            |      ✓ |            ✓ |
| Input `1×3×224×224`  |      ✓ |            ✓ |
| Regression output    |      ✓ |            ✓ |
| Loss calculation     |      ✓ |            ✓ |
| Gradient calculation |      ✓ |            ✓ |
| Weight update        |      ✓ |            ✓ |
| GPU acceleration     |     No |  ✓ NVIDIA T4 |
| Main device          |    CPU |         CUDA |

The environments currently use different PyTorch versions:

```text
Laptop:
PyTorch 2.14.1+cu130

Google Colab:
PyTorch 2.11.0+cu130
```

This difference has not prevented the experiments from running successfully.

Before final large-scale training, the project environment and relevant package versions should be documented or pinned sufficiently to improve reproducibility.

---

## 17. Repository Structure

The project structure will grow as the methodology becomes defined.

Planned structure:

```text
drone-6dof-pose-estimation/

│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── models/
│
├── notebooks/
│
├── results/
│
├── scripts/
│
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

Directories and files will be created only when they are needed by the project workflow.

---

## 18. Planned Training Pipeline

The final training pipeline is expected to follow:

```text
Images
   ↓
Dataset
   ↓
DataLoader
   ↓
Image preprocessing / augmentation
   ↓
CNN backbone
   ↓
Feature representation
   ↓
Regression head
   ↓
Position + orientation
   ↓
Pose loss
   ↓
Backpropagation
   ↓
Optimizer
   ↓
Updated model
```

The training objective will combine position and orientation errors.

Conceptually:

```text
L = L_position + λ L_rotation
```

The exact formulation of the rotation loss and the value of λ will be investigated experimentally.

---

## 19. Evaluation

The final system will be evaluated using quantitative metrics.

Planned measurements include:

* Position error in meters
* Orientation error in degrees
* Training loss
* Validation loss
* Test-set performance
* Inference time
* Model size / computational cost when relevant

For orientation, the primary evaluation should use a rotation-aware angular error rather than simply subtracting Euler angles.

Results should be reported consistently across different architectures.

The main reference for initial quantitative evaluation will be the Parrot Bebop 2 odometry.

---

## 20. Model Comparison

If project progress allows, multiple architectures will be evaluated using the same dataset, training protocol and evaluation metrics.

Potential comparison:

| Model           | Position Error | Orientation Error | Inference Time | Computational Cost |
| --------------- | -------------: | ----------------: | -------------: | -----------------: |
| ResNet-18       |              — |                 — |              — |                  — |
| ResNet-34       |              — |                 — |              — |                  — |
| EfficientNet-B0 |              — |                 — |              — |                  — |

The first priority is obtaining a reliable baseline.

Additional architectures will only be evaluated if they do not compromise completion of the end-to-end system.

---

## 21. ROS and Bebop Integration

After obtaining a functional pose-estimation model, the system will be integrated with ROS and the Parrot Bebop 2.

The intended pipeline is:

```text
Bebop camera
     ↓
Image
     ↓
Pose estimation model
     ↓
[x,y,z,qx,qy,qz,qw]
     ↓
ROS
```

The initial objective is visual pose estimation and validation.

Autonomous navigation or control will only be considered if the pose-estimation pipeline is sufficiently reliable and project time permits.

---

## 22. Experiment Log

Important experiments will be documented throughout the project.

For each experiment, record:

* Date
* Objective
* Model
* Dataset
* Parameters
* Training configuration
* Loss
* Metrics
* Observations
* Conclusions

This log will also serve as a basis for the final project report.

---

## 23. Current Status — October 7, 2026

### Environment

* [x] Git repository created
* [x] GitHub repository configured
* [x] SSH authentication configured
* [x] Python virtual environment created
* [x] PyTorch installed
* [x] torchvision installed
* [x] Required Python libraries installed
* [x] Local environment verified
* [x] ResNet-18 tested locally
* [x] `requirements.txt` created

### Practical PyTorch

* [x] Basic forward pass tested
* [x] Regression output tested
* [x] Loss calculation tested
* [x] Backpropagation tested
* [x] Gradients verified
* [x] Weight updates verified
* [x] Same basic training pipeline tested in Google Colab
* [x] Local CPU execution verified
* [x] Google Colab GPU execution verified

### Learning phase

* [ ] MNIST practical experiment
* [ ] Controlled parameter experiments
* [ ] Loss/accuracy visualization
* [ ] CNN experiment
* [ ] Neural-network regression experiment
* [x] Basic ResNet-18 regression/training pipeline verification

### Visual pose / dataset

* [ ] Extract initial DJI video frames
* [ ] Test COLMAP locally
* [ ] Define coordinate system
* [ ] Define camera configuration
* [ ] Define camera-to-drone relationship
* [ ] Capture Bebop images + odometry
* [ ] Synchronize images and poses
* [ ] Compare COLMAP poses with Bebop odometry
* [ ] Build first real 6-DoF dataset

### Real model

* [ ] Train first real 6-DoF model
* [ ] Evaluate position errors
* [ ] Evaluate orientation errors
* [ ] Improve dataset/model
* [ ] Compare architectures
* [ ] Generate final results

### Integration

* [ ] Integrate visual pose estimation with ROS
* [ ] Validate with Bebop sequences
* [ ] Evaluate final inference pipeline

### Finalization

* [ ] Final experiments
* [ ] Final visualizations
* [ ] Documentation
* [ ] Repository cleanup
* [ ] Final conclusions

---

## 24. Current Development Focus

The project is now moving from environment preparation and isolated technical verification into the **real data and pose-generation stage**.

The immediate priorities are:

1. Complete a short practical MNIST experiment to reinforce the PyTorch training workflow.
2. Extract a small number of frames from existing DJI Mini 3 Pro videos.
3. Test COLMAP on those frames.
4. Define the pose representation and coordinate conventions for the Bebop dataset.
5. Capture synchronized Bebop images and odometry.
6. Process the images and evaluate COLMAP-based camera poses.
7. Compare COLMAP estimates against Bebop odometry.
8. Build the first real 6-DoF dataset.
9. Train the first ResNet-18 pose-estimation model.
10. Evaluate the model quantitatively.

The project will prioritize completing this end-to-end baseline before adding additional technologies.

---

## 25. Current Research Direction

The central research question is:

> **Can a neural network learn to estimate the 6-DoF pose of a drone from visual information alone, using image/pose data generated and validated through visual reconstruction and reference measurements?**

The intended final system is:

```text
Training:

Images + reference poses
        ↓
      Dataset
        ↓
    Neural network
        ↓
   Learned model


Inference:

New drone image
        ↓
   Neural network
        ↓
[x,y,z,qx,qy,qz,qw]
        ↓
 Visual 6-DoF pose
```

The key distinction is that reference systems such as odometry, COLMAP or Vicon may be used during **dataset creation and evaluation**, but the final visual estimator should not require them during inference.

---

## 26. Scope Control

Given the remaining project time, the project follows a priority-based scope.

### Required

* Real image dataset
* 6-DoF pose representation
* Pose reference/validation methodology
* ResNet-18 baseline
* Training and evaluation
* Position and orientation metrics
* Functional visual inference pipeline
* Final documentation

### Desirable

* ResNet-34
* EfficientNet-B0
* Improved data augmentation
* Additional trajectories/environments
* ROS integration
* DJI-based generalization experiment

### Optional

* Vicon-based validation
* Gaussian Splatting
* Additional reconstruction/SLAM methods
* More extensive architecture comparisons

Optional components will only be included if the core end-to-end system has already been completed.

---
