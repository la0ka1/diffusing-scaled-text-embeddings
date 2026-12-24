# Scaling and Distilling Text Embeddings for Better Diffusibility

<p align="center">
  <a href="https://la0ka1.github.io/diffusing-scaled-text-embeddings/"><img alt="Blog" src="https://img.shields.io/badge/Blog-GitHub%20Pages-2ea44f.svg"></a>
  <a href="https://arxiv.org/abs/2610.01016"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.01016-b31b1b.svg"></a>
  <a href="https://openreview.net/forum?id=FWXkieRZzd"><img alt="OpenReview" src="https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13.svg"></a>
  <a href="https://huggingface.co/collections/la0ka1/diffusing-scaled-text-embeddings-6abd7ff3c91fd70bd749c197"><img alt="Weights" src="https://img.shields.io/badge/Weights-Hugging%20Face-ffcc4d.svg"></a>
  <a href="https://la0ka1.github.io/files/slides_diffusing_scaled_text_embeddings.pdf"><img alt="Slides" src="https://img.shields.io/badge/Slides-PDF-d97706.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

Code for the ICLR 2027 paper [**Scaling and Distilling Text Embeddings for Better Diffusibility**](https://arxiv.org/abs/2610.01016).

Continuous diffusion language models (DLMs) are a promising alternative to autoregressive models, and they are
latent diffusion on text embeddings.

<p align="center">
  <a href="figures/pipeline.svg"><img src="figures/pipeline.svg" alt="The circled frozen encoder maps tokens to embeddings. Training adds noise to those embeddings and trains a denoiser to recover them. Sampling starts from noise, repeatedly denoises, then decodes the embeddings into tokens." width="85%"></a>
</p>

Which text embedding makes the best latent space for them,
i.e. is the most diffusible? We fix the DLM to the recent [ELF](https://github.com/lillian039/ELF)
framework and change only the embedding:

- **Scaling.** Replacing the [T5-small](https://huggingface.co/google-t5/t5-small) encoder of ELF
  with [T5Gemma-2](https://huggingface.co/google/t5gemma-2-270m-270m) lowers the generative
  perplexity (Gen. PPL) by about 40% at the same entropy on OWT generation.
- **Distilling.** Distilling the T5Gemma-2 encoder into a student improves diffusibility further,
  reducing Gen. PPL from 19.3 to 17.8 at real-text entropy and sampling more stably.

<p align="center">
  <img src="figures/teaser.png" alt="Left: Gen. PPL against entropy for ELF on different embeddings. Right: the candidates of one position in the T5Gemma-2 and in the student embedding space" width="80%">
</p>

We distill the student to fit the soft labels obtained from the teacher, which are the predicted probabilities that the teacher decoder outputs:

<p align="center">
  <a href="figures/distillation.png"><img src="figures/distillation.png" alt="Distillation pipeline: the frozen teacher decoder reads the student's embeddings, and the student matches the teacher's token probabilities" width="80%"></a>
</p>

This repository offers the sampling code and the [checkpoints](https://huggingface.co/collections/la0ka1/diffusing-scaled-text-embeddings-6abd7ff3c91fd70bd749c197) to
reproduce the paper's results, and also the training code for distillation and diffusion  training. It is
adapted from [ELF-pytorch](https://github.com/Ugness/ELF-pytorch), a PyTorch reproduction of ELF.

## Setup

```bash
pip install -r requirements.txt
```

No need for a Hugging Face login here for sampling and evaluation. But you would need one if you want to do distillation and diffusion training, where you need [T5Gemma-2](https://huggingface.co/google/t5gemma-2-270m-270m), accept the terms on its [model page](https://huggingface.co/google/t5gemma-2-270m-270m) and run `hf auth login` first.

## Sample from the released checkpoints

```bash
python sample.py --ckpt ELF-M-T5Gemma2distilled --out samples.json --n 1024 --sc 3 --nfe 512 # generate and store samples
python evaluate.py --samples samples.json # report Gen. PPL and entropy
```

`--ckpt` takes the name of a released checkpoint (auto-downloaded from Hugging Face), or
your own `model.pt`; `--sc` is the self-conditioning guidance scale and `--nfe` is the number of
sampling steps.[^1] Expected results, mean over 3 seeds with 1024 samples:[^2]

| `--ckpt` | `--sc` | `--nfe` | Gen. PPL | Entropy |
| --- | --- | --- | --- | --- |
| [`ELF-B-T5Gemma2`](https://huggingface.co/la0ka1/ELF-B-T5Gemma2) | 1 | 64 | 38.5 | 5.41 |
| [`ELF-B-T5Gemma2distilled`](https://huggingface.co/la0ka1/ELF-B-T5Gemma2distilled) | 1 | 256 | 31.2 | 5.44 |
| [`ELF-M-T5Gemma2`](https://huggingface.co/la0ka1/ELF-M-T5Gemma2) | 2 | 256 | 19.3 | 5.44 |
| [`ELF-M-T5Gemma2distilled`](https://huggingface.co/la0ka1/ELF-M-T5Gemma2distilled) | 3 | 512 | 17.8 | 5.45 |
| real text | | | 15.4 | 5.43 |

<p align="center">
  <a href="figures/sampling.png"><img src="figures/sampling.png" alt="Gen. PPL against entropy over the sampling grid, for ELF-B and ELF-M on T5Gemma-2 and on the student" width="85%"></a>
</p>

[^1]: The SDE sampler with churn 1.5 and noise scale 2.0. Sampling needs only the ELF checkpoint
    and the tokenizer: ELF decodes its embeddings with its own head, so the encoder is never loaded.
    It fits in 16 GB of GPU memory at the default `--batch-size 64`.
[^2]: T5Gemma-2 with ELF-B never reaches the entropy of real text on our sampling grid, so its
    row is the setting with the highest entropy.

To get a quick preview of the generated samples, see `examples/`.

To reproduce the real-text PPL and MAUVE w.r.t. held-out OpenWebText:

```bash
python data.py --out data/owt --heldout-only                         # data/owt_heldout
python evaluate.py --real data/owt_heldout --n 256                   # real-text row
python evaluate.py --samples samples.json --mauve data/owt_heldout   # adds MAUVE
```

## Train your own models

Below are the full distillation and diffusion-training pipeline, with 8 H100 GPUs. You can also skip step 2 and step3 will directly load our released student ([`T5Gemma-2-270M-OWTdistilled`](https://huggingface.co/la0ka1/T5Gemma-2-270M-OWTdistilled)) by default.

```bash
## 1. Tokenize OpenWebText into ~9.0M sequences of up to 1024 tokens, and use the last ~0.2M documents for the held-out set
python data.py --out data/owt

## 2. Distillation. 50,000 steps at a global batchsize of 256 (8 x 32); best held-out checkpoint in runs/student/best.pt
torchrun --standalone --nproc_per_node=8 distill.py --data data/owt --out runs/student

## 3. Train ELF for 5 epochs at a global batchsize of 512.
torchrun --standalone --nproc_per_node=8 train.py --data data/owt --out runs/student_elf_m \
    --encoder runs/student/best.pt --model ELF-M --batch-size 8 --accum 8
## This commented command loads the released student encoder by default, as there's no --encoder argument.
# torchrun --standalone --nproc_per_node=8 train.py --data data/owt --out runs/student_elf_m --model ELF-M --batch-size 8 --accum 8

## 4. Sample and evaluate
python sample.py --ckpt runs/student_elf_m/model.pt --out samples.json --n 1024 --sc 3 --nfe 512
```

Change the `--model` argument to train different sizes of ELF models and play with other kwargs as below.

```bash
# ELF-B
torchrun --standalone --nproc_per_node=8 train.py --data data/owt --out runs/student_elf_b \
    --encoder runs/student/best.pt --model ELF-B --batch-size 16 --accum 4
# Use T5Gemma-2 as the encoder instead of the student
torchrun --standalone --nproc_per_node=8 train.py --data data/owt --out runs/t5gemma2_elf_m \
    --encoder google/t5gemma-2-270m-270m --model ELF-M --batch-size 8 --accum 8
# distillation ablations: hard labels, and regressing the teacher's embeddings
torchrun --standalone --nproc_per_node=8 distill.py --data data/owt --out runs/student_ce --objective ce
torchrun --standalone --nproc_per_node=8 distill.py --data data/owt --out runs/student_mse --objective mse
```

`--batch-size` is per GPU and `--accum` is the number of gradient accumulation steps; change them together to keep the global batch at 512. Use `--resume <out>/checkpoint.pt` to continue an interrupted run.

## Files

| File | Content |
| --- | --- |
| `data.py` | OpenWebText token cache and held-out split |
| `encoders.py` | frozen encoder (T5Gemma-2 or the student), embedding normalization, checkpoint download |
| `distill.py` | distillation of the student |
| `train.py` | ELF-B / ELF-M training on a chosen embedding |
| `sample.py` | sampling and decoding to text |
| `evaluate.py` | Gen. PPL, unigram entropy, MAUVE |
| `elf/` | the ELF model, flow matching losses, sampler, Muon optimizer |
| `docs/` | source of the project page (`docker compose up` in it for a local preview) |
| `examples/` | 16 generated sequences per released model |

## Acknowledgement

The files in `elf/` and the metrics in `evaluate.py` are derived from
[ELF-pytorch](https://github.com/Ugness/ELF-pytorch) (MIT License; its notice is kept in
`LICENSE`), and the data format in `data.py` follows [ELF](https://github.com/lillian039/ELF).

## Citation

```bibtex
@article{zhang2026scaling,
  title={Scaling and Distilling Text Embeddings for Better Diffusibility},
  author={Zhang, Zekai and Tian, Yunjie and He, Yanjin and Zhang, Xiaoyan and Zhao, Dongdi and Qu, Qing and Fu, Di},
  journal={arXiv preprint arXiv:2610.01016},
  year={2026}
}
```
