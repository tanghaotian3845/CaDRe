# CaDRe: Causal Dual Readout of MLLM Embeddings for Text-to-Image Person Re-identification

![CaDRe framework](assets/framework.png)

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


