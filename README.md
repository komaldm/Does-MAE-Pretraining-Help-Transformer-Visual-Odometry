<div align="center">

# 🚗 Does MAE Pretraining Help Transformer Visual Odometry?
## Part II — TSformer-VO with Domain-Adapted MAE Initialisation on KITTI

### Monocular Visual Odometry • Video Transformer • Self-Supervised Pretraining • Controlled Comparison

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-TSformer--VO_ViT--B-FFB000?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-KITTI_Odometry-1F6FEB?style=for-the-badge)
![Task](https://img.shields.io/badge/Task-Monocular_VO-8A2BE2?style=for-the-badge)

**A controlled study of whether initialising a transformer for monocular visual odometry from a
KITTI-adapted Masked Autoencoder improves its pose accuracy compared with training from scratch.**

[Overview](#-project-overview) •
[Method](#%EF%B8%8F-method) •
[Data](#-data) •
[Results](#-results-and-evaluation) •
[Analysis](#-why-drift-improves-heading-bias) •
[Usage](#-usage) •
[Video](#-demonstration-video)

<br>

<img src="figures/videos/vo_seq03.gif" width="95%" alt="Trajectories on KITTI sequence 03">

*KITTI sequence 03 (never used in training): camera view and the growing trajectories of the models against the ground truth*

</div>

---

## 📌 Project Overview

Learned monocular visual odometry (VO) needs ground-truth camera poses, which are expensive to
collect, so models such as **TSformer-VO** are usually trained from scratch on only four labelled
KITTI sequences. Its original authors reported that ImageNet-pretrained weights did not help.

This repository presents **Part II** of the study. It takes the ViT-B encoder that was adapted to
driving scenes with a Masked Autoencoder in
**[Part I](https://github.com/komaldm/Reconstruction-of-Kitti-Raw-Sequence-with-Masked-Auto-Encoder-MAE-Self-Supervise-Model.)**,
uses it to initialise TSformer-VO, and compares the result with the **same model trained from random
weights** under the same data, recipe and evaluation.

### 🎯 Research Question

> **Does initialising TSformer-VO from an MAE encoder adapted to unlabelled driving images reduce the
> pose error on unseen KITTI sequences, compared with random initialisation?**

- **H₁:** MAE initialisation gives lower error on the KITTI odometry metrics.
- **H₀:** it gives no improvement.

### 🏁 Answer in One Line

> **Partly supported.** MAE initialisation lowered the translational drift by **12.5%**, the rotational
> drift by **21.2%** and the per-frame translation error by **10.4%**; the per-frame rotation error
> rose by **35.5%** and the absolute trajectory error stayed about equal (**+2.0%**).

---

## ✨ Key Features

| Feature | Description |
|:---|:---|
| 🧠 MAE Weight Transfer | KITTI-adapted MAE encoder loaded into the spatial part of TSformer-VO |
| ⏱️ Space–Time Attention | Divided temporal and spatial attention over two-frame clips |
| 🟰 Matched Baseline | Scratch model with the same architecture, positions, data, recipe and seed |
| 🔒 Blocked Validation | Last 10% of each training sequence, no near-copies of training clips |
| 📏 Independent Evaluation | 7-DoF alignment; t_err, r_err, ATE, RPE; checked against the released paper model |
| 🧭 Heading-Bias Analysis | Separates per-frame accuracy from accumulated drift |
| 🎬 Trajectory Videos | Camera view next to growing trajectories of all models |

---

## 🏗️ Method

### Overall Pipeline

```mermaid
flowchart TD
    A["🖼️ Part I: KITTI-adapted<br/>MAE ViT-B encoder"] --> C["C3: TSformer-VO<br/>MAE initialisation"]
    B["🎲 Random weights"] --> D["A-full: TSformer-VO<br/>from scratch"]
    C --> E["Shared recipe<br/>2-frame clips · 192×640<br/>sequences 00, 02, 08, 09"]
    D --> E
    E --> F["Predict test sequences<br/>01, 03, 04, 06, 07, 10"]
    F --> G["Chain relative poses<br/>into a trajectory"]
    G --> H["7-DoF alignment<br/>(Umeyama)"]
    H --> I["📊 Metrics<br/>t_err · r_err · ATE · RPE"]

    style A fill:#fef9c3,stroke:#ca8a04,color:#111827
    style B fill:#e5e7eb,stroke:#6b7280,color:#111827
    style C fill:#dcfce7,stroke:#16a34a,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style E fill:#dbeafe,stroke:#2563eb,color:#111827
    style F fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style G fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style H fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style I fill:#fce7f3,stroke:#db2777,color:#111827
```

### TSformer-VO Block (×12)

```mermaid
flowchart LR
    A["Patch embedding<br/>16×16 patches<br/>2 frames × 480"] --> B["Temporal attention<br/>same patch,<br/>other frame"]
    B --> C["Temporal<br/>output layer"]
    C --> D["Spatial attention<br/>within each frame"]
    D --> E["MLP"]
    E --> F["Class token →<br/>linear head<br/>6 pose values"]

    style A fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style C fill:#e5e7eb,stroke:#6b7280,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style E fill:#dcfce7,stroke:#16a34a,color:#111827
    style F fill:#fce7f3,stroke:#db2777,color:#111827
```

The model takes a two-frame clip and regresses the relative pose **(α, β, γ, tₓ, t_y, t_z)**: three
Euler angles and the translation. The loss is the mean squared error over the six normalised pose
values, with equal weight on angles and translations.

### Weight Transfer (C3)

| Part of TSformer-VO | Initialised from |
|:---|:---|
| Patch embedding, class token | MAE encoder |
| Spatial attention, MLP, layer norms | MAE encoder |
| Temporal attention | Copy of the spatial attention of the same block |
| Temporal output layer | **Zero** — each frame passes through exactly as in the MAE encoder at start |
| Linear pose head | Random |

The scratch model **A-full** uses the same fixed sine–cosine positions and the same zero temporal
output layer, so the two networks are identical before their weights are set.

### What Differs Between the Two Runs

| Setting | A-full (scratch) | C3 (MAE) |
|:---|:---:|:---:|
| Initialisation | Random | KITTI-adapted MAE |
| Frozen layers | None | Spatial parts of blocks 0–7 |
| Layer-wise LR decay | 1.0 | 0.75 |
| Trained parameters | 121.1 M | 63.8 M of 121.5 M |

---

## 🛠️ Hardware and Software

| Component | Specification |
|:---|:---|
| GPU | 1 × NVIDIA Quadro RTX 5000 (16 GB) |
| Framework | PyTorch, timm |
| Model size | 121.5 M parameters (ViT-B width, 768 channels, 12 heads) |
| Training time | A-full: 11.6 h (46 epochs) · C3: 12.1 h (51 epochs) |
| Inference | 20.4 ms (A-full) · 20.1 ms (C3) per two-frame clip, fp16, batch 1 |

---

## 🗂 Data

| Set | Sequences | Use |
|:---|:---|:---|
| Training | First 90% of 00, 02, 08, 09 | 13,374 clips |
| Validation | Last 10% of 00, 02, 08, 09 (blocked) | 1,482 clips — model selection only |
| Test | 01, 03, 04, 06, 07, 10 | 5,570 clips — never used for training or selection |

- Consecutive two-frame clips share a frame, so a **random** clip split would place near-copies of
  training clips in validation. The **blocked** split avoids this.
- Sequence 05 was not tested, as a precaution: its raw drive was on the initially planned MAE
  pretraining list.

---

## ⚙️ Training Recipe (Shared by Both Runs)

| Setting | Value |
|:---|:---|
| Input | 2-frame clips, stride 1, 192 × 640, left colour camera |
| Optimiser | AdamW, weight decay 0.05 |
| Learning rate | Peak 1.5 × 10⁻⁵, 5-epoch warm-up, cosine to 10⁻⁶ |
| Batch size | 8 |
| Regularisation | Drop path 0.2, attention dropout 0.1 |
| Stopping | At most 70 epochs; stop after 10 epochs without a lower validation loss |
| Checkpoint | Lowest validation loss (A-full: epoch 36 · C3: epoch 41) |
| Other | fp16, gradient clipping 1.0, seed 2023, ImageNet normalisation |

---

## 📂 Project Structure

```text
.
├── Transformer_code/
│   ├── tsformer_model.py        # TSformer-VO with divided space–time attention
│   ├── vo_model.py              # builds the model for each initialisation, weight transfer
│   ├── vo_data.py               # KITTI clips, blocked split, augmentation
│   ├── pose_utils.py            # Euler angles, pose chaining, normalisation
│   ├── train_vo.py              # training
│   ├── predict_vo.py            # test predictions and metrics
│   ├── compare_runs.py          # tables comparing runs
│   ├── measure_heading_bias.py  # per-frame heading bias and scatter
│   ├── check_convention.py      # checks the Euler convention against the public code
│   └── prepare_paper_ckpt.py    # converts the released TSformer-VO-1 checkpoint
│
├── Visualizations/
│   ├── plot_losses_Transformer.py
│   └── plot_trajectories_Transformer.py
│
└── figures/
    ├── losses/                  # training and validation curves
    ├── trajectories/            # aligned trajectories per sequence
    └── videos/                  # trajectory video (GIF + MP4)
```

> **Weights:** the checkpoints exceed GitHub's 100 MB limit and are attached to the
> [Releases](../../releases) page.

---

## 🚀 Usage

### 1. Install Dependencies

```bash
pip install torch timm numpy pillow opencv-python matplotlib pandas scipy
```

### 2. Data

Download the [KITTI odometry dataset](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)
(colour images and ground-truth poses), and the KITTI-adapted MAE encoder `mae_encoder_best.pth`
from Part I.

### 3. Train

```bash
# C3 — MAE initialisation
python Transformer_code/train_vo.py --variant kitti_mae \
    --init_path weights/mae_encoder_best.pth --model_size base \
    --freeze_blocks 8 --layer_decay 0.75 \
    --lr 1.5e-5 --warmup_epochs 5 --batch_size 8 --epochs 70 --patience 10 \
    --checkpoint_path checkpoints/C_kitti_mae_70ep

# A-full — from scratch, same recipe
python Transformer_code/train_vo.py --variant scratch --model_size base \
    --lr 1.5e-5 --warmup_epochs 5 --batch_size 8 --epochs 70 --patience 10 \
    --checkpoint_path checkpoints/A_full_70ep
```

### 4. Evaluate and Compare

```bash
python Transformer_code/predict_vo.py --checkpoint_path checkpoints/C_kitti_mae_70ep \
    --sequences 01 03 04 06 07 10
python Transformer_code/predict_vo.py --checkpoint_path checkpoints/A_full_70ep \
    --sequences 01 03 04 06 07 10

python Transformer_code/compare_runs.py --baseline A-full \
    --runs A-full=checkpoints/A_full_70ep C3=checkpoints/C_kitti_mae_70ep
```

### 5. Figures

```bash
python Visualizations/plot_losses_Transformer.py --out figures/losses
python Visualizations/plot_trajectories_Transformer.py --out figures/trajectories
```

---

## 📊 Results and Evaluation

### Metrics

| Metric | Meaning |
|:---|:---|
| **t_err** (%) | Translational drift over 100–800 m sub-sequences (KITTI protocol) |
| **r_err** (°/100 m) | Rotational drift over the same sub-sequences |
| **ATE** (m) | Absolute trajectory error after 7-DoF alignment |
| **RPE trans** (m) | Per-frame translation error |
| **RPE rot** (°) | Per-frame rotation error |

### Mean Test Errors (Sequences 01, 03, 04, 06, 07, 10)

| Metric | A-full (scratch) | C3 (MAE) | Change |
|:---|:---:|:---:|:---:|
| t_err (%) ↓ | 18.65 | **16.32** | 🟢 −12.5% |
| r_err (°/100 m) ↓ | 8.93 | **7.04** | 🟢 −21.2% |
| ATE (m) ↓ | **48.12** | 49.09 | ⚪ +2.0% |
| RPE trans (m) ↓ | 0.193 | **0.172** | 🟢 −10.4% |
| RPE rot (°) ↓ | **0.163** | 0.220 | 🔴 +35.5% |

### Per-Sequence Test Errors

| Metric | Model | 01 | 03 | 04 | 06 | 07 | 10 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| t_err (%) | A-full | **17.75** | 24.68 | **4.29** | **29.75** | **11.85** | 23.60 |
| | C3 | 26.30 | **10.86** | 5.44 | 30.24 | 14.12 | **10.96** |
| r_err (°/100 m) | A-full | **4.57** | 13.67 | **4.37** | **9.24** | 11.12 | 10.62 |
| | C3 | 6.95 | **5.68** | 5.04 | 10.29 | **8.94** | **5.33** |
| ATE (m) | A-full | **108.37** | 23.98 | **3.73** | 75.08 | 35.82 | 41.73 |
| | C3 | 166.07 | **8.80** | 3.90 | **69.84** | **24.80** | **21.14** |
| RPE trans (m) | A-full | **0.391** | 0.111 | 0.088 | 0.298 | 0.127 | 0.141 |
| | C3 | 0.395 | **0.075** | 0.088 | **0.278** | **0.084** | **0.115** |
| RPE rot (°) | A-full | **0.212** | **0.155** | **0.106** | **0.179** | **0.150** | **0.174** |
| | C3 | 0.281 | 0.186 | 0.135 | 0.275 | 0.221 | 0.225 |

- On **03 and 10**, C3 lowered t_err, r_err and ATE by **49% to 63%**.
- On **07**, C3 had lower r_err (−20%) and ATE (−31%) but higher t_err (+19%).
- On **01**, the longest and fastest route, A-full was better.
- The mean ATE is dominated by sequence 01; without it, **C3 has the lower ATE on four of the
  remaining five sequences**.

### Training Behaviour

<p align="center">
  <img src="figures/losses/curves.png" width="100%" alt="Training curves">
</p>
<p align="center"><em>(a) Training and validation loss · (b) validation translation RMSE per axis · (c) validation rotation RMSE per angle. Blue: A-full (scratch); red: C3 (MAE). Dots mark the epoch with the lowest validation loss.</em></p>

- C3 had a **lower validation loss in the first ~15 epochs** (0.68 against 0.91 at epoch 2).
- C3 reached a translation RMSE of about 10.5 cm per axis after **2 epochs**, a level A-full first
  reached around **epoch 21**.
- The best validation losses were nearly equal (0.292 for C3, 0.295 for A-full), and A-full showed
  the larger train–validation gap.

### Trajectories

<p align="center">
  <img src="figures/trajectories/traj_all.png" width="100%" alt="Trajectories on all test sequences">
</p>
<p align="center"><em>Top view of the test trajectories after 7-DoF alignment. On 03, 07 and 10 the C3 trajectory stays closer to the ground truth, while the A-full trajectory bends away gradually.</em></p>

<table>
<tr>
<td align="center" width="50%">

**Sequence 03 — Rural, Curved**

<img src="figures/trajectories/traj_03.png" width="100%" alt="Sequence 03">

</td>
<td align="center" width="50%">

**Sequence 10 — Rural, Curved**

<img src="figures/trajectories/traj_10.png" width="100%" alt="Sequence 10">

</td>
</tr>
<tr>
<td align="center">

**Sequence 07 — Urban Loop**

<img src="figures/trajectories/traj_07.png" width="100%" alt="Sequence 07">

</td>
<td align="center">

**Sequence 01 — Highway**

<img src="figures/trajectories/traj_01.png" width="100%" alt="Sequence 01">

</td>
</tr>
</table>

---

## 🧭 Why Drift Improves: Heading Bias

Per-frame heading error: its **bias** (mean), **scatter** (standard deviation) and **sum** over the
sequence, in degrees.

| Seq. | A-full bias | A-full scatter | A-full sum | C3 bias | C3 scatter | C3 sum |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 | −0.090 | 0.381 | −98 | −0.071 | 0.335 | −78 |
| 03 | −0.093 | 0.120 | **−74** | −0.009 | 0.213 | **−7** |
| 04 | −0.034 | 0.053 | −9 | −0.034 | 0.074 | −9 |
| 06 | +0.077 | 0.566 | +85 | −0.006 | 0.590 | −7 |
| 07 | −0.069 | 0.163 | **−76** | −0.010 | 0.294 | **−11** |
| 10 | −0.090 | 0.227 | **−108** | −0.013 | 0.354 | **−15** |

- The scratch model has a **consistent heading bias** of 0.07°–0.09° per frame, which adds up to
  **74°–108°** of heading error on sequences 03, 07 and 10.
- The bias of the MAE-initialised model is **7 to 10 times smaller** on these sequences, so its
  accumulated heading error stays between −7° and −15°, even though its frame-to-frame scatter is
  larger.
- **In this setup, the lower drift of C3 comes from a lower bias, not from smaller per-frame errors.**
  This also explains why C3 has better drift (r_err) but worse per-frame rotation (RPE rot).

---

## 🔍 Context: Original Paper and Reproduction

| Model | t_err | r_err | ATE | RPE trans | RPE rot |
|:---|:---:|:---:|:---:|:---:|:---:|
| TSformer-VO-1, as printed in the paper | 19.6 | 6.1 | 47.0 | 0.306 | 0.232 (0.188)* |
| A-full (scratch, ViT-B) | 18.65 | 8.93 | 48.12 | 0.193 | 0.163 |
| C3 (MAE, ViT-B) | 16.32 | 7.04 | 49.09 | 0.172 | 0.220 |

\*0.188 with the evaluation code of this study. The released TSformer-VO-1 checkpoint, evaluated with
this repository's code, reproduces the reported t_err, r_err, ATE and RPE trans within 2% on every
test sequence. The models differ in size, recipe and validation split, so this is **not** a
controlled comparison.

---

## 🎬 Demonstration Video

### 🎞️ Trajectories on KITTI Sequence 03

Camera view on the left; on the right the ground truth and the trajectories of the models, drawn
up to the current frame and aligned with the same 7-DoF alignment as the metrics.

<div align="center">

<img src="figures/videos/vo_seq03.gif" width="95%" alt="VO trajectories on KITTI sequence 03">

**▶️ [Full-length video (MP4)](figures/videos/vo_seq03.mp4)**

</div>

---

## 🧪 Development Workflow

```mermaid
flowchart LR
    A["Part I:<br/>MAE pretraining"] --> B["Weight transfer"]
    B --> C["Matched scratch<br/>baseline"]
    C --> D["Training with<br/>blocked validation"]
    D --> E["Test predictions"]
    E --> F["Metrics +<br/>paper check"]
    F --> G["Heading-bias<br/>analysis"]

    style A fill:#fef9c3,stroke:#ca8a04,color:#111827
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style C fill:#dbeafe,stroke:#2563eb,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style E fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style F fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style G fill:#fce7f3,stroke:#db2777,color:#111827
```

---

## ⚠️ Limitations

- **One run per model** (seed 2023): differences of a few per cent, such as the ATE (+2.0%), are within
  the variation that can be expected between runs.
- **Six test sequences:** means depend strongly on single routes, as sequence 01 shows for the ATE.
- **Three differences between the runs:** C3 differs from A-full in freezing and layer-wise decay as
  well as in initialisation.
- **ImageNet and KITTI contributions not separated.**
- **The scratch model was trained at one learning rate only.**

---

## 🔮 Future Improvements

- MAE initialisation with **no frozen layers**, to separate the effect of the weights from freezing.
- **Several random seeds** for each model.
- An **ImageNet-MAE-only** initialisation, to measure what the KITTI stage adds.
- **Fewer labelled sequences**, to test whether the benefit grows when labels are scarcer.
- Pretraining on **two frames or video** (CroCo, VideoMAE) and **DINOv2** features, aimed at the
  per-frame rotation error.

---

## 📚 References

1. **A. O. Françani and M. R. O. A. Maximo** — "Transformer-Based Model for Monocular Visual
   Odometry: A Video Understanding Approach," IEEE Access, 2025.
2. **K. He et al.** — "Masked Autoencoders Are Scalable Vision Learners," CVPR 2022.
3. **G. Bertasius, H. Wang and L. Torresani** — "Is Space-Time Attention All You Need for Video
   Understanding?" ICML 2021.
4. **A. Geiger, P. Lenz and R. Urtasun** — "Are We Ready for Autonomous Driving? The KITTI Vision
   Benchmark Suite," CVPR 2012.
5. **H. Zhan, C. S. Weerasekera, J.-W. Bian and I. Reid** — "Visual Odometry Revisited: What Should Be
   Learnt?" ICRA 2020.
6. **S. Umeyama** — "Least-Squares Estimation of Transformation Parameters Between Two Point
   Patterns," IEEE TPAMI, 1991.

---

## 📄 Acknowledgments

This work was carried out as the group project of the **Machine Learning and Deep Learning** course
of the **VIBOT MSc Programme, Université de Bourgogne**.

**Team:** Komal Dawood · Sadia Saeed · Xining Li · Terryl Ngueti Ngouadjio

We thank **Professor Joaquin Rodriguez
** (Université Clermont Auvergne) for project supervision and
**Prof. David Fofi** (VIBOT Programme Director, Université de Bourgogne) for academic guidance.
The model builds on the public TSformer-VO code and Meta's MAE.

---

<div align="center">

### 🚗 Does MAE Pretraining Help Transformer Visual Odometry? — Part II

**Monocular VO | TSformer-VO | MAE Initialisation | KITTI**

*From self-supervised driving features to camera motion.*

</div>
