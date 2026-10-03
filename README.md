# LightRR: A Lightweight Network for Single Image Reflection Removal

Official PyTorch implementation of **LightRR** (CVPR 2026).

LightRR is a lightweight U-shaped network built from three components:

- **AFM Block** (Asymmetric Frequency Mamba) — a Mamba state-space block that
  first applies a Haar DWT, then models the artifact-rich low-frequency
  component with a 2D SSM while passing high-frequency details through.
- **WDD / WSU** — wavelet decomposition downsampling and wavelet synthesis
  upsampling, replacing interpolation / sub-pixel sampling so that
  high-frequency detail is preserved losslessly.
- **Knowledge distillation** — a pretrained teacher supervises the lightweight
  encoder during training only; the teacher is discarded at inference.

**9.50 M parameters, 9.62 GFLOPs** (224×224) — 3.01 % of RDNet's parameters and
5.22 % of its FLOPs.

---

## Results

Four real-world benchmarks. Cell format: `PSNR / SSIM`.
`w/o Nature` is trained on synthetic VOC pairs + real pairs only; `w Nature`
additionally uses the Nature dataset.

| Setting | Real20 | Objects | PostCard | Wild | Average |
|---|---|---|---|---|---|
| w/o Nature | 24.48 / 0.841 | 26.74 / 0.921 | 24.91 / 0.907 | 26.71 / 0.912 | **25.88 / 0.911** |
| w Nature | 25.12 / 0.837 | 27.31 / 0.923 | 25.31 / 0.916 | 27.40 / 0.912 | **26.39 / 0.915** |

Complexity comparison (from the paper's Table 2):

| Method | Params (M) | GFLOPs |
|---|---|---|
| ERRNet | 162.62 | 359.18 |
| DSIT | 326.96 | 233.18 |
| RDNet | 315.71 | 184.21 |
| **LightRR (ours)** | **9.50** | **9.62** |

---

## Installation

Python 3.8, CUDA 12.2, PyTorch 2.4.0.

```bash
conda create -n lightrr python=3.8 -y
conda activate lightrr
pip install -r requirements.txt
```

`mamba-ssm` and `causal-conv1d` compile CUDA kernels and must match your
torch/CUDA build:

```bash
pip install causal-conv1d==1.4.0
pip install mamba-ssm==2.2.2
```

The perceptual loss and the distilled encoder use `torchvision` pretrained VGG19,
which is downloaded automatically on first use.

---

## Data

Dataset root defaults to `./datasets_link/reflection-removal`; override with
`--data_root`. See `DATASET.md` for download links and the exact layout.

```
reflection-removal/
├── train/
│   ├── VOCdevkit/VOC2012/PNGImages/
│   ├── real/
│   └── nature/
└── test/
    ├── real20_420/
    ├── SIR2/{SolidObjectDataset,PostcardDataset,WildSceneDataset}/
    └── Nature/
```

All images are cropped to 224×224. Synthetic pairs are composited on the fly
from VOC2012 / real / nature transmissions and reflection layers.

---

## Training

The paper uses a two-stage schedule: 40 epochs of distillation (full objective
including `L_distill`), then 40 epochs of fine-tuning without `L_distill`.

```bash
# stage 1 + 2 (--model sirs_baseline_distill selects the distillation wrapper)
CUDA_VISIBLE_DEVICES=0 python train_S.py \
  --inet LightRR_9M --model sirs_baseline_distill --name lightrr \
  --nEpochs 80 --SynTrain_set all --batchSize 4 --lr 0.0002
```

The default two-stage boundary is 40 epochs. It can be changed explicitly with
`--distill_epochs`; the VGG19 teacher extracts layers `[2, 7, 12, 21]`, and
the corresponding four LightRR encoder scales are trained with per-scale MSE
feature distillation. The decoder always uses the image-based student encoder,
so VGG is not executed during inference.

The teacher is frozen: VGG19 is not trained, and the `embeddings` adapter that
maps its features into the four LightRR encoder spaces is frozen too (the
adapter is only ever used by the teacher path and is never executed at
inference). Teacher targets are detached, so `L_distill` updates the student
encoder only and cannot be lowered by shrinking the teacher side.

VGG19 is instantiated and loaded once per run; the perceptual loss and the
distillation teacher share the same copy.

Quick smoke test on a small subset:

```bash
CUDA_VISIBLE_DEVICES=0 python train_S.py --debug \
  --inet LightRR_9M --model sirs_baseline_distill --name debug
```

`--debug` forces `--nEpochs 40` while `--distill_epochs` stays at 40, so the
smoke test only exercises stage 1 and never reaches the fine-tuning stage.

`train.py` is the shared entry point; `train_S.py` and `train_L.py` only set
`--preset` (`S`, `L`), which selects the dataset implementation and fusion
settings.

Checkpoints go to `checkpoints/<name>/<timestamp>/weights/`, the log to
`checkpoints/<name>/<timestamp>/logs/log`. PSNR/SSIM are reported every epoch on
Real20, Objects, PostCard and Wild, plus an `Avg` line.

Resume:

```bash
python train_S.py --inet LightRR_9M --model sirs_baseline_distill \
  --name lightrr --resume \
  --weight_path ./weights/lightrr/lightrr_ep58.pt
```

---

## Evaluation

Evaluate the released checkpoint on all four benchmarks:

```bash
python eval_sirs.py \
  --inet LightRR_9M --model sirs_baseline_distill \
  --name lightrr_eval --if_align --resume \
  --weight_path ./weights/lightrr/lightrr_ep58.pt
```

Single dataset:

```bash
python scripts/test_sirs.py \
  --inet LightRR_9M --model sirs_baseline_distill --name quick --resume \
  --weight_path ./weights/lightrr/lightrr_ep58.pt
```

Parameter count:

```bash
python scripts/count_model_params.py --inet LightRR_9M
```

---

## Released checkpoint

Download the **w/o Nature** checkpoint from [Baidu Netdisk](https://pan.baidu.com/s/1hHmA2Ufh5zbJQ5tDZWMzxw?pwd=u6ln) (extraction code: `u6ln`).

| File | `--inet` | Params | Notes |
|---|---|---|---|
| `weights/lightrr/lightrr_ep58.pt` | `LightRR_9M` | 9.50 M | best epoch of the `w/o Nature` training setting |

```python
import torch
from models.arch import LightRR_9M

model = LightRR_9M().cuda()
ckpt = torch.load("weights/lightrr/lightrr_ep58.pt", map_location="cpu")
model.load_state_dict(ckpt["weight"])   # also holds epoch / iterations / opt_g / lr_scheduler_g
model.eval()
```

---

## Repository layout

```
.
├── train.py, train_S.py, train_L.py
├── eval_sirs.py                       # multi-dataset evaluation
├── engine.py                          # training loop, metrics, logging
├── data/                              # dataset loaders, split lists
├── models/
│   ├── arch/lightrr.py                # LightRR network (AFM block, WDD/WSU)
│   ├── arch/torch_wavelets.py         # DWT / iDWT
│   ├── sirs_baseline_distill.py       # training wrapper (losses, optimizer, eval)
│   ├── base_model.py
│   ├── losses.py                      # reconstruction / perceptual / distillation losses
│   ├── vgg.py
│   ├── networks.py
│   └── base_block/                    # SSIM, MS-SSIM, focal frequency, MMD
├── options/                           # command line options
├── util/                              # logging, image I/O, metrics
├── tools/mutils.py
├── scripts/                           # debug / eval-loop / param-count helpers
└── weights/lightrr/                   # released checkpoint
```

---

## Citation

```bibtex
@inproceedings{yin2026lightrr,
  title     = {LightRR: A Lightweight Network for Single Image Reflection Removal},
  author    = {Yin, Wenbin and Zhang, Junkang and Yang, Sunzhe and Fang, Faming and Zhang, Guixu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## License

MIT, see `LICENSE`.
