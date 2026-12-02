# ViT_model: A Small Vision-Language Model (ViT + Q-Former + LLM)

A from-scratch, BLIP-2-style vision-language model (VLM) built in PyTorch with Hugging Face `transformers`. A frozen Vision Transformer encodes the image, a trainable **Q-Former** compresses it into a handful of query embeddings, and a small causal language model (SmolLM, fine-tuned with LoRA) turns those embeddings into text.

The project is meant for learning and experimentation. It uses small models and a 200k-sample subset of Conceptual Captions, so it can be trained on a single consumer GPU or an Apple Silicon Mac.

## Architecture

```
Image ──► ViT (google/vit-base-patch16-224, frozen)
              │  patch features
              ▼
        Q-Former (DistilBERT + cross-attention blocks, 32 learnable queries)
              │  query embeddings
              ▼
        Adapter (Linear → ReLU → Linear)
              │  projected into LLM embedding space
              ▼
        SmolLM-135M-Instruct + LoRA  ──►  generated caption / answer
```

| Component | Model / setting |
|---|---|
| Vision encoder | `google/vit-base-patch16-224` |
| Q-Former text backbone | `distilbert-base-uncased` with added cross-attention blocks |
| Learnable queries | 32 (configurable via `n_queries`) |
| Language model | `HuggingFaceTB/SmolLM-135M-Instruct` (Qwen3-0.6B and SmolLM2-360M also referenced) |
| LLM fine-tuning | LoRA (r=64, alpha=128) on q/k/v/o/gate/up/down projections |
| Dataset | Conceptual Captions, first 200k rows (`flax-community/conceptual-captions-12`) |

Training happens in two stages:

1. **Q-Former pre-training** aligns image and text with a symmetric CLIP-style contrastive loss. It supports three attention modes: `uni_modal`, `multi_modal` and `multi_modal_causal`.
2. **VLM training** connects the pre-trained Q-Former to the LLM through the adapter. Image embeddings are inserted between a prompt prefix and the assistant response, and the model is trained on caption generation. Training uses `accelerate` with bf16 mixed precision, gradient accumulation, a cosine LR schedule with warmup, and TensorBoard logging.

## Repository structure

```
ViT_model/
├── networks/
│   └── vlm.ipynb                 # Notebook with toy experiments for understanding the architecture
└── vlm_train/
    ├── vit_model.py              # Sanity check: load ViT and inspect embedding shapes
    ├── language_model.py         # Sanity check: chat generation with SmolLM2
    ├── q_former_train.py         # Stage 1: contrastive Q-Former training
    ├── lm_train.py               # Stage 2: Q-Former + adapter + LoRA LLM training
    ├── basic_inference.py        # Q-Former image-text similarity grid + Recall@K
    ├── test_generation.py        # Generate captions from a trained VLM
    ├── networks/
    │   ├── q_former.py           # Q-Former, attention-mask builder, save/load helpers
    │   └── lm_to_vlm.py          # LM_2_VLM: wires Q-Former + adapter + LoRA LLM
    ├── datasets/
    │   ├── cc_dataloader.py      # Image-caption dataset for Q-Former training
    │   └── lm_dataloader.py      # Prompt/response dataset for VLM training
    └── utils/
        ├── filter_dataset.py     # Download the 200k Conceptual Captions index to Parquet
        ├── calculate_recall.py   # Image-to-text and text-to-image Recall@K
        └── utils.py              # Similarity-grid visualisation helpers
```

## Getting started

### Requirements

- Python 3.12
- PyTorch (CUDA, Apple MPS or CPU; the device is picked automatically)
- `transformers`, `peft`, `accelerate`, `datasets`, `pyarrow`, `pillow`, `numpy`, `tqdm`, `rich`, `tensorboard`

```bash
git clone https://github.com/lalaa-a/ViT_model.git
cd ViT_model
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch transformers peft accelerate datasets pyarrow pillow numpy tqdm rich tensorboard
```

### 1. Prepare the data

Create the caption index, then download the images into `dataset/cc_images/` (for example with [`img2dataset`](https://github.com/rom1504/img2dataset)). The dataloaders expect this layout:

```
dataset/
├── conceptual-captions-200k.parquet   # columns: url, caption
└── cc_images/
    └── 00000/000001964.jpg ...
```

```bash
python -m vlm_train.utils.filter_dataset
```

### 2. Train the Q-Former

```bash
python -m vlm_train.q_former_train
```

Checkpoints are written to `models/trained_qformer/best` and `models/trained_qformer/latest`.

### 3. Train the VLM

```bash
accelerate launch -m vlm_train.lm_train
```

This loads the Q-Former from `models/trained_qformer/best` and saves checkpoints to `models/vlm_peft/{best,latest,final}`. Logs go to `logs/` and can be viewed with `tensorboard --logdir logs`.

### 4. Inference

```bash
# Generate descriptions for sample images with the trained VLM
python -m vlm_train.test_generation

# Evaluate Q-Former retrieval and produce a similarity grid
python -m vlm_train.basic_inference
```

The scripts use hard-coded paths and model names (for example `MODEL_PATH` in `basic_inference.py` and `ckpt_path` in `test_generation.py`). Edit these to match your checkpoints.

## Key hyperparameters

| Stage | Batch size | Learning rate | Epochs |
|---|---|---|---|
| Q-Former | 8 | 1e-4 for cross-attention and queries, 1e-5 for the DistilBERT backbone | 10 |
| VLM | 8 (×4 grad. accumulation) | 1e-4 for Q-Former, 5e-4 for the adapter | 5 |

## Notes

- Model weights, datasets and the `models/` and `logs/` folders are not included in the repo. Do not commit large files; use Git LFS or host weights elsewhere.
- This is an educational implementation, not a production model. Expect simple captions rather than strong visual reasoning.

## Acknowledgements

- [BLIP-2](https://arxiv.org/abs/2301.12597) for the Q-Former idea
- [ViT](https://arxiv.org/abs/2010.11929), [DistilBERT](https://arxiv.org/abs/1910.01108) and [SmolLM](https://huggingface.co/HuggingFaceTB)
- [Conceptual Captions](https://ai.google.com/research/ConceptualCaptions/) dataset
