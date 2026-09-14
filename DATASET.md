# Dataset preparation

The data is not redistributed with this repository. Download it, then place it
at `./datasets_link/reflection-removal` (a directory or a symlink), or pass
`--data_root /path/to/reflection-removal` to override.

## Expected layout

```
reflection-removal/
├── train/
│   ├── VOCdevkit/
│   │   ├── VOC2012/
│   │   │   └── PNGImages/               # transmission images (VOC2012)
│   │   └── VOC2012_224_train_png.txt    # training subset list (copy in data/)
│   ├── real/                            # real transmission images
│   └── nature/                          # nature transmission images
└── test/
    ├── real20_420/                      # 20 real pairs, resized to 420
    ├── SIR2/
    │   ├── SolidObjectDataset/
    │   ├── PostcardDataset/
    │   └── WildSceneDataset/
    └── Nature/
```

Synthetic folders use this layout:

```
<dataset>/
├── blended/              # network input  (reflection + transmission)
├── transmission_layer/   # ground truth target
└── reflection_layer/     # reflection layer only
```

Training pairs are composited on the fly by `data/sirs_dataset_dual.py`: a
transmission image (VOC2012 / real / nature) is blended with a reflection layer,
with random alpha and geometric transforms. The test sets are read from disk.

## Where to download

- **VOC2012** — <https://host.robots.ox.ac.uk/pascal/VOC/voc2012/>. Only
  `PNGImages` is needed; the 224px training subset list used by this repo is
  already included as `data/VOC2012_224_train_png.txt`.
- **SIR2, real20, Nature** — the standard SIRR benchmark, published with
  [ERRNet (CVPR 2019)](https://github.com/Vandermode/ERRNet) and
  [DualReflectionNet (ECCV 2022)](https://github.com/ceciliavision/DualReflectionNet).
  Download from those repos and mirror the layout above.
- File list for the real20 test split: `data/real_test.txt`.

## Relevant options

| Flag | Default | Meaning |
|---|---|---|
| `--data_root` | `./datasets_link/reflection-removal` | dataset root (highest priority) |
| `--base_dir` | `./datasets_link/reflection-removal` | fallback dataset root |
| `--SynTrain_set` | `all` | `all`, `1k`, or a digit to cap the number of synthetic samples |
| `--real20_size` | `420` | resize for the real20 test set |
| `--if_align` | on | 4× alignment pre-processing |
| `--short_eval` | off | evaluate only on real20 |

`--debug` switches to a small subset with `nThreads=0` and a few epochs, for
quick smoke tests.
