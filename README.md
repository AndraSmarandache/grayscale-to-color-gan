# Grayscale Image Colorization with GANs + DINOv2

Automatic colorization of grayscale photos, using a curriculum-trained GAN refined with a DINOv2 semantic cross-attention stage.

Bachelor's Thesis, Faculty of Automation, Computers and Electronics, University of Craiova, 2026.
Author: **Andra-Maria Smarandache**. Advisor: **Costin Bădică**.

[See colorization examples](#qualitative-comparison) · [What is in this repository](#what-is-in-this-repository) · [Explore the demo](#web-demo)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GAN-orange)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b)

---

## Summary

The final thesis model combines a GAN trained in LAB color space with a semantic color consistency loss (SCCL), a colorfulness curriculum and a DINOv2 cross-attention refinement stage. On a 500-image external holdout, re-run on the same split for every model, it lands close to well-known colorization baselines but does not beat the strongest one:

<div align="center">

| Model | PSNR (dB) | SSIM |
|---|---|---|
| Zhang et al. 2016 | 25.16 | 0.344 |
| DDColor (2023) | 25.62 | 0.398 |
| Zhang et al. 2017 | **27.10** | **0.469** |
| SCCL (thesis) | 26.94 | 0.444 |
| SCCL + DINOv2 refinement (thesis) | 26.99 | 0.436 |

500-image external holdout, seed 42. Baselines were re-run on the identical split, not copied from papers.

</div>

### What I checked after the thesis

The thesis credited the curriculum with a +3.69 dB gain. When I audited that result, the two checkpoints behind it turned out to have been trained under different conditions, so the gap cannot be attributed to training order alone. A later controlled study on a compact model, with identical minibatches and only their order changed, found no reliable benefit from showing vivid images first (−0.32 dB, 95% interval −0.96 to +0.31). I report the thesis numbers above as they were measured, and I no longer claim the +3.69 dB as an effect of the curriculum.

### Qualitative comparison

![Qualitative comparison against literature baselines](assets/readme/qualitative_comparison.jpg)

---

## How it works

The pipeline is trained in two independent stages.

**Step 1, curriculum-trained generator (SCCL).** A ResNet-18 U-Net generator with a PatchGAN discriminator, trained in LAB color space (predicts only the `a`/`b` channels; `L` passes through unchanged). Training runs `Warmup -> Adversarial`, each 20 epochs, under a 5-term loss:

- L1 + perceptual + saturation losses
- Adversarial (PatchGAN) loss
- **SCCL** (Semantic Color Consistency Loss): a frozen DINOv2-S backbone provides dense patch tokens, and patches with cosine similarity above 0.5 are penalized for being colored differently, enforcing "one object, one color"

Sampling follows a **colorfulness curriculum**: each image is scored with the Hasler-Süsstrunk (2003) metric, and the sampling distribution shifts from vivid-heavy (alpha = 2) to uniform (alpha = 0) over training.

**Step 2, DINOv2 semantic conditioning.** Applied after Step 1, on a frozen SCCL checkpoint, as a fully separate run with no curriculum. A cross-attention refinement block queries the spatial encoder features against frozen DINOv2 patch tokens (keys and values) to sharpen semantically grounded color decisions.

### Generator architecture

![ResNet-18 U-Net generator architecture](assets/readme/unet_architecture.png)

---

## What is in this repository

This repository holds the earlier experimental pipeline that led to the final model: the ResNet-18 U-Net generator, the PatchGAN discriminator, and the loss functions I tried along the way (total variation, contrast, spatial color affinity, no-grey and an uncertainty head). The SCCL, curriculum and DINOv2 training code described above is not included here.

| You can | How |
|---|---|
| Read the model and loss code | [`src/models`](src/models), [`src/losses`](src/losses) |
| Follow the experiments | [`notebooks/`](notebooks), written for Google Colab. The uncertainty notebook includes saved outputs. |
| Prepare a COCO subset | [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) |
| Run the web explorer | [`web/`](web), with a checkpoint you train from the notebooks. No pretrained weights are published. |
| Learn the background | [`book/`](book), ten short chapters from neurons to GAN training, written while preparing the thesis |

## Repository structure

```
grayscale-to-color-gan/
├── notebooks/          Colab notebooks: every experiment, training run, and ablation
├── scripts/
│   └── prepare_dataset.py      Dataset cleaning and subset creation
├── src/
│   ├── data/            ColorizationDataset and dataloaders
│   ├── models/           Generator (ResNet-18 U-Net) and PatchGAN discriminator
│   ├── losses/           L1, perceptual, saturation, SCCL, adversarial
│   ├── training/         Training loop and utilities
│   └── utils/            Visualization and metrics
├── web/                 Streamlit demo app (see below)
├── book/                 Background chapters
└── paper/
    └── references.bib
```

---

## Web demo

`web/` contains a Streamlit app for exploring the model interactively. The screenshots below show the interface and example predictions. Local inference needs a trained model checkpoint.

- **Results**: LAB decomposition (`L` input, predicted `a`/`b`, final colorization) with per-channel downloads
- **Network Explorer**: U-Net feature maps
- **Uncertainty**: predictive uncertainty visualization
- **Model Comparison**: runs every checkpoint on the same image side by side

![Web demo screenshot](assets/readme/web_demo.png)

<details>
<summary>More screenshots from the model explorer</summary>

<img width="1368" height="532" alt="Screenshot 2026-06-12 174110" src="https://github.com/user-attachments/assets/53eb8d0b-347c-4976-90ac-c5449c055a63" />
<img width="1883" height="903" alt="Screenshot 2026-06-12 173010" src="https://github.com/user-attachments/assets/a53ca10e-e52b-4095-af62-89c276318489" />
<img width="1883" height="908" alt="Screenshot 2026-06-12 173110" src="https://github.com/user-attachments/assets/a29a70bc-f551-4ca5-be69-28a8a45fb104" />
<img width="1907" height="906" alt="Screenshot 2026-06-12 172700" src="https://github.com/user-attachments/assets/260bb57e-be81-4c0d-9b4a-d22baa363347" />
<img width="1895" height="912" alt="Screenshot 2026-06-12 173351" src="https://github.com/user-attachments/assets/d74c8a1e-ab5d-4126-967c-b6cd7f75c3d4" />

</details>

To run locally, place a checkpoint from the [training notebooks](notebooks/) in `models/` at the repository root, then run:

```bash
python -m pip install -r web/requirements.txt
python -m streamlit run web/streamlit_app.py
```

See the [web app guide](web/README.md) for checkpoint naming and FastAPI setup.

---

## Setup (training)

All experiments run on **Google Colab** with Google Drive as storage. No local install is required for training.

**1. Mount Google Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**2. Clone the repository into Colab**

```python
!git clone https://github.com/AndraSmarandache/grayscale-to-color-gan.git
%cd grayscale-to-color-gan
```

**3. Install dependencies**

```python
!pip install torch torchvision scikit-image tqdm Pillow numpy
```

---

## Dataset preparation

Training uses a **15,000-image subset of COCO 2017** (80/20 train/val split, 256x256), plus a fully held-out **5,000-image external Kaggle set** (`aayush9753/image-colorization-dataset`) used only to check generalization, never for training or validation.

```python
# scripts/prepare_dataset.py, configure these paths first
DRIVE_DATASET_PATH      = "/content/drive/MyDrive/datasets/coco"
SUBSET_DATASET_PATH     = "/content/drive/MyDrive/datasets/coco_subset_16000"
NUM_IMAGES_TO_EXTRACT   = 16000
```

```python
!python scripts/prepare_dataset.py
```

Or import individual steps if you have already completed some:

```python
from scripts.prepare_dataset import remove_grayscale_images, create_subset, count_images

remove_grayscale_images(DRIVE_DATASET_PATH)   # step 1, remove grayscale images
create_subset(...)                             # step 2, create the training subset
count_images(SUBSET_DATASET_PATH)              # step 3, verify final count
```

After running, manually spot-check a sample to catch any near-grayscale images the automated filter missed.

---

## Training

Open the relevant notebook in `notebooks/` and run cells in order. Each one documents its own observations and intermediate results.

| Parameter | Default | Notes |
|---|---|---|
| `batch_size` | 16 | Reduce to 8 if OOM on a T4 |
| `n_epochs` | 20 + 20 | Warmup (no GAN), then adversarial; curriculum runs throughout |
| `lr` | 1e-4 | Adam, beta1=0.5, beta2=0.999 (warmup phase uses 5e-5) |
| `SIZE` | 256 | Input resolution |
| SCCL similarity threshold | 0.5 | Cosine similarity on frozen DINOv2-S (ViT-S/14) patch tokens |

---

## Results

See the [summary table](#summary) and the [qualitative comparison](#qualitative-comparison).

---

## Citation

```bibtex
@thesis{smarandache2026colorization,
  title  = {Automatic Image Colorization via GAN Training, Colorfulness
            Curriculum Learning, and DINOv2 Semantic Conditioning},
  author = {Smarandache, Andra-Maria},
  school = {University of Craiova, Faculty of Automation, Computers and Electronics},
  year   = {2026},
  note   = {Advisor: Costin B\u{a}dic\u{a}}
}
```
