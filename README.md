<h1 align="center">AVT: Attack on Vision Transformer</h1>

<p align="center">
  <img src="https://img.shields.io/badge/type-course%20project%20(2021)-informational" alt="Course project">
  <img src="https://img.shields.io/badge/framework-PyTorch%20%2B%20foolbox-ee4c2c" alt="PyTorch + foolbox">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT"></a>
</p>

<p align="center">
  <a href="Project_2_Report.pdf"><b>Project report (PDF)</b></a>
</p>

**TL;DR.** A white-box robustness study of a small Vision Transformer (ViT) trained on CIFAR-10. The report observes that strong multi-step attacks (PGD, C&W, DeepFool) on their own fool this ViT less often than expected, while one-step FGSM works on many samples but not all of them. The code therefore runs a **cascaded attack**: FGSM is applied repeatedly, then one Basic Iterative Method (BIM) step, then a series of PGD attacks, and each stage only attacks the images that are still classified correctly. The report gives a **98% attack success rate** on the undefended ViT (ε = 4) and **45%** against an input-resizing defence (ε = 10), measured on 100 correctly classified test images.

> This is a 2021 graduate course project (Md Nazmul Karim and Umar Khalid, University of Central Florida). It is not a peer-reviewed publication.

---

## Method

<p align="center"><img src="docs/assets/avt_pipeline.svg" width="900" alt="AVT attack pipeline"></p>

| Stage | foolbox attack (`main.py`, lines 180-192) |
|---|---|
| 1 | `FGSM()` x 5 |
| 2 | `LinfBasicIterativeAttack()` x 1 |
| 3 | `LinfPGD(steps=5, abs_stepsize=1/255, random_start=True)` |
| 4 | `LinfPGD(steps=5/10/15/20/30, abs_stepsize=ε, random_start=True)` |

**Threat settings.**
* **Undefended model:** ε = 4/255 (`main.py`, line 300). An attack succeeds if the ViT's prediction on the adversarial image differs from the label.
* **Resize defence:** ε = 10/255 (`main.py`, line 226). The adversarial image is also bilinearly resized to 16x16 and classified again. An attack succeeds only if both predictions agree and are wrong.

ε is applied in the model's normalised input space, which is [-1, 1] (mean 0.5, std 0.5).

**Victim model.** `VisionTransformer` from `vit.py`: 32x32 input, patch size 2, embedding dim 80, depth 20, 20 heads, MLP ratio 4. The trained weights are in [`mdl.pth`](mdl.pth) (12.7 MB, stored under the key `"model"`).

## Results

These numbers are copied from the project report ([Project_2_Report.pdf](Project_2_Report.pdf), Section 3, Figures 3 and 4).

| Victim | ε (perturbation bound) | Attack success rate |
|---|:-:|:-:|
| Normally trained ViT | 4 | **98%** |
| ViT + image-resizing defence | 10 | **45%** |

The report also notes:
* Fig. 3: on the undefended model, the success rate stops increasing once ε reaches 4.
* Fig. 4: on the defended model, the success rate increases roughly linearly with ε, up to the maximum allowed value of 10.

## Installation

The original instructions were `pip install foolbox`, plus PyTorch and torchvision. `main.py` imports `torch`, `torchvision`, `foolbox`, `eagerpy`, `numpy`, `pandas`, `matplotlib` and `Pillow`:

```bash
conda create -n avt python=3.8 -y
conda activate avt
pip install torch torchvision foolbox eagerpy "numpy<1.24" pandas matplotlib pillow
```

`numpy<1.24` is needed because `main.py` uses `np.long`, which NumPy 1.24 removed.

## Usage

`main.py` expects the checkpoint at `./model/mdl.pth` and writes images into `./Images/...`. Create both before you run it. CIFAR-10 is downloaded automatically into the repository root.

```bash
mkdir -p model Images/Normal_model Images/Defended_model Images/Clean_Images
cp mdl.pth model/mdl.pth
python main.py        # the original README estimates 5-6 minutes
```

`main.py` runs the following steps:
1. It selects the first 100 correctly classified CIFAR-10 test images and saves them to `Correct_images.npy` and `Correct_labels.npy`.
2. It runs the attack cascade against both the undefended and the defended setting and prints the attack success rate for each.
3. It writes the adversarial images to `Images/` and indexes them in `Adversarial_Images_{Normal,Defended}_model.csv`.
4. It reloads the saved images and checks the success rate again (the expected value is 100).

The device is hard-coded to `cuda:1` (lines 28, 416-417). On a machine with a single GPU, run the script with `CUDA_VISIBLE_DEVICES` set so that the GPU you want is visible as device 1, or change those lines locally.

> The commands above are copied from the original README and code. They were not re-run for this documentation update.

## Repository structure

```
.
├── main.py                 # data selection, attack cascade, evaluation (undefended + resize defence)
├── vit.py                  # VisionTransformer (adapted from timm)
├── mdl.pth                 # trained CIFAR-10 ViT weights
├── Project_2_Report.pdf    # project report
├── docs/assets/            # README figures
├── CITATION.cff
└── LICENSE
```

## Citation

```bibtex
@misc{karim2021avt,
  title  = {{AVT}: Attack on Vision Transformer},
  author = {Karim, Md Nazmul and Khalid, Umar},
  year   = {2021},
  note   = {Course project, University of Central Florida},
  howpublished = {\url{https://github.com/nazmul-karim170/AVT-Attack-On-Vision-Transformer}}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The attacks use [foolbox](https://github.com/bethgelab/foolbox) with [EagerPy](https://github.com/jonasrauber/eagerpy). `vit.py` is adapted, with small modifications, from [`timm`](https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py) (Apache-2.0); its source note is kept in the file header.

## License

Released under the [MIT License](LICENSE).
