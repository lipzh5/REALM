<div align="center">
<h1>REALM: A Coarse-to-Fine Generative Framework<br>for Embodied Reactive Listening</h1>
<p align="center">
  Peizhen Li &emsp; Longbing Cao &emsp; Yang Zhang
</p>

<p align="center">
  <strong>Accepted at ICLR 2027</strong>
</p>
<p>
  <a href="https://iclr.cc/Conferences/2027"><img alt="ICLR 2027 Accepted" src="https://img.shields.io/badge/ICLR_2027-Accepted-purple.svg"></a>
  <a href="https://arxiv.org/abs/2609.33095"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2609.33095-b31b1b.svg"></a>
  <a href="https://lipzh5.github.io/REALM/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-green.svg"></a>
  <a href="https://www.youtube.com/watch?v=Tf5mpd5S8VQ"><img alt="Video Demo" src="https://img.shields.io/badge/Video-Demo-1f425f.svg"></a>
  <a href="#-citation"><img alt="BibTeX" src="https://img.shields.io/badge/Cite-BibTeX-1f425f.svg"></a>
</p>
<p><strong>From speaker audio to embodied reactive listening.</strong><br>REALM generates natural listener facial expressions and head movements, bringing audio-driven listening behaviors to the physical <strong>Ameca humanoid robot</strong>.</p>
</div>

<div align="center">
  <a href="https://www.youtube.com/watch?v=Tf5mpd5S8VQ">
    <img src="./docs/static/images/realm-cover.png" width="80%" alt="REALM on Ameca | Embodied Reactive Listening">
  </a>
  <p><strong>REALM on Ameca | Embodied Reactive Listening</strong><br><sub>Audio-driven reactive listening demonstrated on the physical Ameca humanoid robot using offline-generated motion.</sub><br><a href="https://www.youtube.com/watch?v=Tf5mpd5S8VQ">▶ Watch Full Demo on YouTube</a></p>
</div>

---

## 📰 News

- **Dec 2026:** 🎉 **REALM is accepted at ICLR 2027!**
- **Sep 2026:** Our [paper](https://arxiv.org/abs/2609.33095) is available on arXiv.

## 📖 Overview

Generating natural listener behavior requires both **timely reactions to speaker cues** and **continuous, expressive facial motion**. REALM addresses these challenges using a two-stage generative framework:

1. **Reactive coarse motion generation:** A delay-centered attention prior and an adaptive gate combine speaker audio with listener motion history to predict a coherent expression and head-pose trajectory.
2. **Stochastic expression refinement:** Audio-conditioned stochastic residuals introduce local facial variation, including blinks and smiles, while leaving the coarse head-pose parameters unchanged.
3. **Physical robotic embodiment:** Generated motion is mapped to the **Ameca humanoid robot** through robot-specific motion retargeting and neutral-pose calibration. Our physical robot demonstrations and perceptual user study assess the resulting behavior.

We evaluate REALM on the **ViCo** and **L2L** conversational benchmarks, alongside ablations of temporal alignment, gated fusion, and stochastic refinement.

### ✨ Key Features

- **Delay-aware reactive fusion:** A shifted ALiBi attention prior softly favors preceding speaker cues, while adaptive gating balances responsiveness with listener motion continuity.
- **Coarse-to-fine generative modeling:** A coarse decoder predicts expression and pose; a separate stochastic refinement module improves short-lived facial dynamics without directly perturbing the coarse pose.
- **Embodied listening:** An Ameca retargeting pipeline demonstrates how generated listening behaviors transfer from motion representations to a physical humanoid face.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/lipzh5/REALM.git
cd REALM
```

### 2. Set up the environment

```bash
conda create -n realm python=3.10 -y
conda activate realm
pip install -r requirements.txt
```

The provided `requirements.txt` targets **PyTorch 2.4.0 with CUDA 12.1**. Adjust the PyTorch installation as needed for your machine and CUDA environment.

## 🗄️ Data Preparation

For the ViCo dataset and preprocessing conventions, refer to the [ViCo Challenge Baseline](https://github.com/dc3ea9f/vico_challenge_baseline).

Update the dataset path in [`config/realm.yaml`](config/realm.yaml), especially `data.data_root`, to point to your local prepared data. The ViCo configuration uses 70-dimensional listener motion (64 expression parameters and 6 head-pose parameters).

## 🚀 Inference

The repository provides [`inference.py`](inference.py) as its ViCo test-set inference entry point. Given a compatible trained checkpoint and prepared ViCo data, its command-line interface is:

```bash
python inference.py \
  --config config/realm.yaml \
  --checkpoint /path/to/realm_checkpoint.pt \
  --output_dir results/vico_outputs \
  --gpu_id 0
```

The inference script saves predicted and reference motion arrays and optionally gate activations (`--save_gate`). The robot video demonstrations are based on **offline-generated trajectories**, not live real-time interaction.

> **Checkpoint availability:** Pretrained weights are not currently linked in the public repository. This section will be updated when a downloadable checkpoint is available.

## 🏋️ Training

REALM uses a two-stage training procedure: coarse motion learning followed by expression-specific stochastic refinement. The repository includes the [`train.py`](train.py) entry point, whose command-line interface is:

```bash
python train.py \
  --config config/realm.yaml \
  --stage both \
  --trial realm \
  --gpu_id 0
```

Please review the dataset configuration and required local dependencies before running training or inference. The repository is being updated with additional reproducibility details.

## 🤖 Real-world Embodied Demonstration

REALM-generated listener motions are retargeted to an **Ameca humanoid robot**, with relative neutral-pose calibration and motion smoothing. The demonstrations show **recorded physical robot movements** produced from precomputed trajectories.

**[Watch the Ameca / REALM demonstration](https://www.youtube.com/watch?v=Tf5mpd5S8VQ)**

## 🤝 Contributing

Questions, bug reports, and suggestions are welcome through [GitHub Issues](https://github.com/lipzh5/REALM/issues). Contributions can be proposed through pull requests.

## 💖 Citation

If you find **REALM** useful for your research, please consider ⭐ starring this repository and citing our paper:

```bibtex
@inproceedings{li2027realm,
  title     = {REALM: A Coarse-to-Fine Generative Framework for Embodied Reactive Listening},
  author    = {Li, Peizhen and Cao, Longbing and Zhang, Yang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.33095}
}
```
