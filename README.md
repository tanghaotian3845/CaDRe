# CaDRe: Causal Dual Readout of MLLM Embeddings for Text-to-Image Person Re-identification

A shared Qwen3-VL-Embedding-2B trunk reads every input as
`[instruction; content; readout token]` and is read twice:

- **GRE** (global readout embedding): the last-layer state at the terminal
  readout position, the pretrained embedding head.
- **TRE** (token readout embedding): each content token is L2-normalised and
  passed through `e_i = W1 x + W3 ReLU(BN(W2 x))`, then max-pooled over the
  tokens. Max-pooling is permutation invariant, so TRE carries no position of
  its own. The image side pools the vision tower's merged patches, the text
  side the decoder states at the caption positions, through separate heads.

**LIB** (look-alike identity batching) fills a share `rho` of the batches with
`P` identities that are neighbours in the model's own embedding space, `K`
image-caption pairs each. The neighbour graph is rebuilt every epoch from an
identity bank the training steps fill for free, so there is no extra encoding
pass; the first epoch has no graph and is uniform.

Both readouts are trained with SDM, `L = SDM(f^G) + SDM(f^T)`, and retrieval
ranks by `S = 0.5 * <f^G_t, f^G_v> + 0.5 * <f^T_t, f^T_v>`.

## Layout

```
datasets/            CUHK-PEDES / ICFG-PEDES / RSTPReid, IRRA image augmentation (build.py),
                     look-alike identity batching (sampler.py)
model/backbone.py    shared trunk: one causal pass -> GRE + content tokens + readout attention
model/tre.py         the TRE head
model/build.py       the two readouts and the two SDM terms
model/objectives.py  similarity distribution matching
processor/           training loop and inference
solver/              AdamW and the per-epoch cosine schedule
utils/               options, metrics (GRE / TRE / GRE+TRE), checkpoints, logging
train.py  test.py  run_cadre.sh
```

## Requirements

- Python 3.13, PyTorch 2.7.1 (CUDA 11.8), transformers 5.15.1, qwen-vl-utils 0.0.14,
  prettytable, easydict, pyyaml, tensorboard
- one 80 GB GPU (A800 / A100); training uses gradient checkpointing
- [Qwen3-VL-Embedding-2B](https://huggingface.co/QwenCollective/Qwen3-VL-Embedding-2B)
  with its `scripts/qwen3_vl_embedding.py`, which defines the embedding class
- CUHK-PEDES, ICFG-PEDES and RSTPReid laid out as
  `<root_dir>/<benchmark>/{imgs/, <annotations>.json}`, the
  [IRRA](https://github.com/anosorae/IRRA/) layout

## Training

```bash
sh run_cadre.sh
```

`run_cadre.sh` holds the paper defaults: 768x256 images with IRRA augmentation,
a 112-token text budget, batches of `P=16` identities by `K=4` pairs with
`rho=0.5`, AdamW at lr 3e-5 (TRE heads 3x) with a per-epoch cosine schedule,
16 epochs. Set `DATASET_NAME` to switch benchmark; ICFG-PEDES trains for
`NUM_EPOCH=32` and RSTPReid at `BASE_LR=1e-5`. Logs, `configs.yaml`,
`best.pth` and `last.pth` go to `run_logs/<dataset>/<time>_<name>/`, and both
checkpoints are tested at the end of training.

## Evaluation

```bash
python test.py --config_file run_logs/<dataset>/<time>_<name>/configs.yaml
python test.py --checkpoint <path to .pth>   # a checkpoint that stores its own args
```

Encoding runs at batch size 1: padding a caption batch changes the readout
attention that ranks caption tokens, which moves R1 by a few tenths.

## Results

Text-to-image retrieval on the three benchmarks:

| | R1 | R5 | R10 | mAP | mINP |
|---|---|---|---|---|---|
| CUHK-PEDES | 79.48 | 91.59 | 95.32 | 71.28 | 56.06 |
| ICFG-PEDES | 71.44 | 84.26 | 88.41 | 47.20 | 13.02 |
| RSTPReid | 72.15 | 87.30 | 92.30 | 56.82 | 33.33 |
