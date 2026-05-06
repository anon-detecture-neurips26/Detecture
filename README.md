# Detecture — Sub-Semantic Language Grounding for Texture Segmentation

> Anonymous supplementary code release for the NeurIPS 2026 submission
> *"Sub-Semantic Language Grounding Bridges Texture Perception and Segmentation."*
> All identifying information has been stripped from this archive in
> accordance with the double-blind review policy.

This archive bundles three components that together reproduce every number in
the main results table of the paper:

| Component | Role |
| --- | --- |
| `Qwen2SAM_Detecture/` | **Model.** Architecture, training, evaluation entry points, ablation logs. |
| `Qwen2SAM_Detecture_Benchmark/` | **Benchmark.** 4-method × 3-dataset evaluation suite with the unified fairness protocol described in Appendix E. |
| `DetectureMiner/` | **Data pipeline.** Filters ADE20K (and TextureSAM's CNT-augmented variant) and produces the `~14k`-sample multi-texture training set and the `212`-sample `TextureADE` benchmark split. |

Each subdirectory has its own `README.md` for deeper details. The file you
are reading covers **environment setup → dataset preparation → checkpoint
download → end-to-end reproduction** of the paper's main comparison table.

> Throughout this document, `$PROJECT_ROOT` refers to the directory that
> contains this `README.md`. Replace it with the absolute path you unzip
> the archive into.

---

## 1. Environment setup

The pinned environment used to produce the paper numbers is Python 3.10
with a CUDA 12.4 PyTorch build. Pip-installable dependencies are listed
in [`requirements.txt`](requirements.txt).

```bash
# 1.1 Create and activate the conda environment
conda create -n detecture python=3.10 -y
conda activate detecture

# 1.2 Install pinned Python dependencies
cd $PROJECT_ROOT
pip install -r requirements.txt
# If you are not on CUDA 12.4, drop the "+cu124" suffix from the torch
# pin in requirements.txt and let pip pick a matching wheel.
```

Two non-pip dependencies must be set up manually:

```bash
# 1.3 SAM 3 — the segmentation backbone is not on PyPI, install from source
git clone https://github.com/facebookresearch/sam3.git $HOME/sam3
pip install -e $HOME/sam3
export SAM3_ROOT=$HOME/sam3      # the eval suite resolves SAM3_ROOT dynamically

# 1.4 (Sa2VA baseline only) install a no-op `flash_attn` stub so the
#     HuggingFace static import check passes; Sa2VA actually runs with
#     `use_flash_attn=False`, so the stub does not affect any numbers.
#     A drop-in stub recipe is provided in:
#         Qwen2SAM_Detecture_Benchmark/README.md  (§Install)
```

The full pipeline fits in a single GPU with ≥ 24 GB VRAM. The numbers
reported in the paper were measured on a single NVIDIA H100 NVL (95 GB).

---

## 2. Data preparation

Reproducing the main results requires four evaluation datasets. **The
recommended path is to download the prebuilt splits from the anonymous
HuggingFace release** — together they are ~600 MB and arrive in the
exact layout the benchmark harness expects, so no further preprocessing
is needed. The DetectureMiner pipeline (which produced TextureADE from
ADE20K) is also included in the archive for transparency, but a reviewer
who only wants to reproduce Table 1 does **not** need to run it.

### 2.1 Recommended — download prebuilt splits from HuggingFace

```bash
export DATA_ROOT=$HOME/datasets
mkdir -p $DATA_ROOT

for D in RWTD STLD ADE20k_Detecture CAID; do
    hf download anon-detecture-neurips-2026/$D \
        --repo-type dataset \
        --local-dir $DATA_ROOT/$D
done
```

After download, each dataset is laid out as:

```
$DATA_ROOT/<NAME>/
    ├── metadata.json   # unified schema consumed by master_runner.py
    ├── images/
    ├── masks/
    ├── overlays/
    ├── textures_mask/
    └── summary.json
```

The four datasets and their roles in the paper:

| Dataset | Size | Role in Table 1 |
| --- | --- | --- |
| `RWTD`             | 15 MB  | controlled exact-`K=2` cross-domain texture pairs |
| `STLD`             | 18 MB  | controlled exact-`K=2` matched-domain texture pairs |
| `ADE20k_Detecture` | 27 MB  | TextureADE — the blind variable-`K` benchmark |
| `CAID`             | 549 MB | single-region (`K=1`) auxiliary route |

The `master_runner.py` script reads `~/datasets/<NAME>/metadata.json` for
each route, so as long as `DATA_ROOT=$HOME/datasets` you don't need to
edit any config.

### 2.2 (Advanced) Re-derive `TextureADE` from raw ADE20K with the Miner

If you want to reproduce the *mining* step rather than just download its
output, the DetectureMiner CLI is included in the archive. This requires
the source corpora separately:

| Source | Where to place |
| --- | --- |
| ADE20K (`ADEChallengeData2016/`) | `$DATA_ROOT/ADE20K/` |
| TextureSAM's CNT-augmented ADE20K | `$DATA_ROOT/TextureSAM_ADE20K/` |

```bash
cd $PROJECT_ROOT/DetectureMiner

# 2.2.a Build TextureADE from the natural ADE20K validation split (212 samples).
python -m rwtd_miner.cli ade20k_full \
    --input_root $DATA_ROOT/ADE20K \
    --out        $DATA_ROOT/ADE20k_Detecture \
    --config     ./config.yaml

# 2.2.b Build the training corpus by filtering CNT-augmented ADE20K (~14k samples).
python -m rwtd_miner.cli run \
    --input_root $DATA_ROOT/TextureSAM_ADE20K \
    --out        $DATA_ROOT/Detecture_Train \
    --config     ./config.yaml \
    --adapter    local
```

Stage 4 (region-level VLM annotation) requires an `ANTHROPIC_API_KEY`
environment variable; the annotator uses Claude Haiku 4.5 with the
fixed template described in Appendix C of the paper.

---

## 3. Model weights

The trained Detecture checkpoint (`best.pt`, ~7.5 GB) is **not included**
in this archive. Download it from the anonymous HuggingFace release:

```bash
# Anonymous HuggingFace model release:
#     anon-detecture-neurips-2026/Detecture-NeurIPS

mkdir -p $PROJECT_ROOT/Qwen2SAM_Detecture/checkpoints
hf download anon-detecture-neurips-2026/Detecture-NeurIPS best.pt \
    --local-dir $PROJECT_ROOT/Qwen2SAM_Detecture/checkpoints
```

After download, the path `Qwen2SAM_Detecture/checkpoints/best.pt`
is the default the evaluation scripts resolve — no flag needed.

---

## 4. Reproducing the main results (Table 1)

The benchmark suite is dispatched from a single entry point. From
`$PROJECT_ROOT`:

```bash
cd $PROJECT_ROOT/Qwen2SAM_Detecture_Benchmark

# Reproduce every cell of Table 1 (4 models × 3 datasets)
python master_runner.py
```

The runner reads `datasets_config.yaml` (which expects each dataset's
`metadata.json` at `~/datasets/<NAME>/metadata.json`; tilde expansion is
handled by the runner) and dispatches a fresh Python subprocess per
`(model, dataset)` cell, ensuring clean GPU state. Per-cell results are
written under `Qwen2SAM_Detecture_Benchmark/results/<model>/<dataset>/`.

Useful subset commands while debugging:

```bash
# One dataset across all four models
python master_runner.py --dataset RWTD

# One model across all three datasets
python master_runner.py --model detecture

# Smoke-test on 10 samples without spawning real evals
python master_runner.py --dry-run

# Aggregate per-cell JSONs into a single results table (mIoU / ARI)
python aggregate_results.py
```

The aggregated table reproduces the mIoU and ARI columns of the paper's
Table 1. Column-by-column expected values are listed in
`Qwen2SAM_Detecture_Benchmark/README.md`.

> **Note on the TextureSAM baseline.** Table 1 of the paper includes a
> TextureSAM column. TextureSAM is a SAM-2 fine-tune released by an
> external project; the master runner above does not bundle it. To
> reproduce the TextureSAM column, follow the instructions in
> `Qwen2SAM_Detecture_Benchmark/README.md` to clone the upstream
> TextureSAM repo and point the partition harness at its checkpoint.

---

## 5. Directory structure

```
$PROJECT_ROOT/
├── README.md                       # this file
├── LICENSE
├── requirements.txt                # pinned Python dependencies
│
├── DetectureMiner/                 # data-curation pipeline
│   ├── rwtd_miner/                 # filtering + scoring + extraction core
│   │   ├── cli.py                  # `python -m rwtd_miner.cli ...`
│   │   ├── stages/                 # stage A–D modules
│   │   ├── dataset_adapters/       # ADE20K / COCO / TextureSAM loaders
│   │   └── utils/                  # geometry scoring, mask merging
│   ├── configs/                    # dataset registries, profiles
│   ├── config.yaml                 # default Miner config
│   ├── scripts/                    # bootstrap + utility shell scripts
│   └── README.md
│
├── Qwen2SAM_Detecture/             # the trained model
│   ├── models/                     # architecture (Qwen3-VL + Bridge + SAM 3)
│   ├── training/                   # 2-stage curriculum (Bridge → +LoRA)
│   ├── checkpoints/                # place best.pt here
│   ├── configs/                    # model + training YAMLs
│   ├── ablation/                   # ablation logs reproducing Appendix D
│   └── README.md
│
└── Qwen2SAM_Detecture_Benchmark/   # 4-method × 3-dataset eval suite
    ├── master_runner.py            # single entry point for Table 1
    ├── aggregate_results.py        # JSON → final table
    ├── datasets_config.yaml        # dataset paths + per-model prompts
    ├── eval_*.py                   # per-baseline eval scripts
    ├── steelman/                   # the strict, fair eval variants
    ├── results/                    # populated by master_runner
    └── README.md
```

---

## 6. Citation

Anonymized for double-blind review. A full BibTeX entry will be added
to this README after acceptance.
