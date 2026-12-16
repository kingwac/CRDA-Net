# Cross-resolution domain adaptation for valley bottom extraction from digital elevation models using CRDA-Net

This repository provides the code for CRDA-Net, a deep learning model designed for valley bottom extraction from digital elevation models (DEMs) through cross-resolution unsupervised domain adaptation. The model transfers terrain feature representations learned from labeled 1.5 m DEMs to unlabeled 10 m DEMs, improving valley bottom extraction at coarser spatial resolutions.

## Repository Structure

```text
CRDA-Net/
├── configs/       # Model configurations
├── mmseg/         # Model and dataset implementations
├── tools/         # Training and testing scripts
├── resources/     # Third-party resources
├── pretrained/    # Pretrained weights (not included)
├── README.md
├── requirements.txt
├── LICENSE
└── LICENSES.md
```

## Environment

- Python 3.8.5
- PyTorch 1.9.0
- CUDA 11.1
- MMSegmentation 0.16.0
- MMCV 1.3.7
- NumPy 1.19.2

## Dataset

The model uses three input channels: DEM, TPI, and Slope.

- Source domain: labeled 1.5 m DEMs.
- Target domain: unlabeled 10 m DEMs.

The DEM data and annotations are not included in this repository and must be prepared separately.

## Pretrained Weights

The model uses ImageNet-pretrained MiT-B5 weights.

Download the pretrained weights using:

```bash
bash tools/download_checkpoints.sh
```

Place the weights in `pretrained/mit_b5.pth`.

## Training

```bash
python tools/train.py configs/hrda/crda_net_1p5m_to_10m.py
```

## Testing

```bash
python tools/test.py \
    configs/hrda/crda_net_1p5m_to_10m.py \
    /path/to/checkpoint.pth \
    --eval mIoU mFscore
```

## License

Please refer to `LICENSE` and `LICENSES.md` for licensing information and third-party acknowledgments.