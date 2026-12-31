# LogWeaver

**Generalizable Cross-System Log Anomaly Detection with a Shared Prototype Table.**

> *Paper title, authors, and venue to be filled in upon publication.*

LogWeaver detects anomalies in logs drawn from heterogeneous systems by aligning
their event semantics onto a **shared prototype table**, so that diagnostic
behavior learned on a source system transfers to a target system under few-shot
or zero-label target supervision.

## Overview

Raw logs from different systems use disjoint template vocabularies and
expression forms, which prevents template IDs and raw words from being matched
across systems. LogWeaver addresses this in three stages:

1. **Template parsing.** Raw logs are grouped into templates with Drain.
2. **Action–state semantic decomposition.** Each template is decomposed by an
   LLM into an action–state pair `<V, E>`; GloVe vectors provide semantic
   representations for the decomposed words.
3. **Shared prototype routing and dual-stream detection.** A differentiable
   router maps heterogeneous events onto a shared prototype table. A
   prototype graph stream (GAT over prototype relations) and a sequence stream
   (GRU over event sequences) are fused for anomaly classification.

## Repository Structure

```
LogWeaver/
├── approaches/             # Training / evaluation entry points
│   ├── common/             #   shared config, batch preparation, metrics and evaluator
│   ├── train_h2b.py        #   HDFS -> BGL few-shot transfer
│   ├── train_b2h.py        #   BGL -> HDFS few-shot transfer
│   └── train_zero_label.py #   zero-label cross-system transfer
├── models/                # Detection network, prototype router, prototype GAT
├── preprocessing/         # Log loaders, sequence splitting, registry loader
│   ├── dataloader/        #   dataset-specific loaders (HDFS, BGL, OpenStack, Thunderbird)
│   └── datacutter/        #   train/dev/test splitting
├── parsers/               # Drain log parser
├── semantic/              # Action anchors, LLM client, decomposition, registry builder
├── representations/        # Template-level TF-IDF weighted GloVe vectors
├── module/                # Auxiliary and legacy neural components
├── entities/              # Instance data structures
├── utils/                 # Vocabulary and shared utilities
├── config/                # Project paths, seed/device and logging helpers
├── conf/                  # Drain parsing and masking configurations per dataset
├── requirements.txt
└── LICENSE
```

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Data Preparation

Place the raw logs under `dataset/`, following the paths expected by the
loaders in `preprocessing/dataloader/` and the configurations in `conf/`:

- **Datasets:** HDFS, BGL, OpenStack, Thunderbird.
- **Word vectors:** GloVe 6B.300d (`glove.6B.300d.txt`) in `dataset/`.
- **Semantic registries:** `<DATASET>.registry.json`, mapping each template to
  its `<action, state>` pair, in `dataset/`.

The LLM used for template decomposition reads credentials from environment
variables (never hard-coded):

```bash
export LLM_BASE_URL=<your-compatible-endpoint>
export LLM_API_KEY=<your-api-key>
export LLM_MODEL=<primary-model>          # optional
export LLM_MODEL_FALLBACK=<fallback-model>  # optional
```

## Usage

```bash
# HDFS -> BGL (few-shot target supervision)
python approaches/train_h2b.py

# BGL -> HDFS (few-shot target supervision)
python approaches/train_b2h.py

# Zero-label cross-system transfer: <labeled source> -- <unlabeled target>
python approaches/train_zero_label.py HDFS -- BGL
```

## Configuration

Dataset-specific Drain similarity, depth and masking rules are configured in
`conf/<DATASET>.ini`. Global model and training hyperparameters live in
`approaches/common/config.py`; routing, regularization and split switches are
declared at the top of each entry point.

## Citation

If you use this code, please cite the corresponding paper:

```bibtex
@article{{authors2026logweaver,
  title   = {{Generalizable Cross-System Log Anomaly Detection with a Shared Prototype Table}},
  author  = {{ {{AUTHORS}} }},
  journal = {{ {{VENUE}} }},
  year    = {{2026}}
}}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
