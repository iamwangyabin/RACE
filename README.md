<p align="center"><img src="assets/race-logo.png" width="96" alt="RACE logo"></p>

<h1 align="center">Online Continual AI-Generated Image Detection<br>via Residual Expert Adaptation</h1>
<p align="center"><strong>AAAI 2027</strong></p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.23897">arXiv</a> ·
  <a href="https://huggingface.co/datasets/nebula/GenStream">GenStream Dataset</a> ·
  <a href="https://huggingface.co/nebula/RACE">RACE Checkpoints</a>
</p>

Official implementation of **RACE** (Residual Adaptive Continual Experts) and the **GenStream** benchmark.
GenStream presents real and generated images in a single pass, with overlapping sources and hidden task boundaries. Starting from a detector trained on ProGAN, RACE adds a low-rank residual expert when a feature shift persists. At inference, it selects an expert by matching the image to stored feature signatures.

[![RACE method overview](assets/race-overview.png)](assets/race-overview.png)

On GenStream-50, RACE achieves **70.58% Final AP** with **1.015M residual-expert parameters**.

## Setup

Use Python 3.12 with a CUDA-enabled build of PyTorch.

```bash
python -m pip install -r requirements.txt
```

## Data

The [GenStream protocols and row index](protocols/) cover GenStream-10, 20, 30, and 50. Set `--data-root` to the directory containing the Arrow image shards (e.g., `ProGAN/test.arrow`). For the paper’s face crops, place `forgerynet_face_bboxes_all_generators.parquet` in the same directory.

## Quick start

Train RACE on GenStream-10 with the [default configuration](configs/race.yaml).

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --protocol 10 --seed 1 --data-root /path/to/GenStream
```

Summarize AP and accuracy (Tables 1–2) or expert and replay overhead (Table 4) across completed runs.

```bash
python summarize.py runs/genstream-*/race/seed_*
python summarize.py --overhead runs/genstream-*/race/seed_*
```

## Citation

If you use RACE or GenStream in your research, please cite our paper.

```bibtex
@inproceedings{race2027,
  title     = {Online Continual {AI}-Generated Image Detection via Residual Expert Adaptation},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
