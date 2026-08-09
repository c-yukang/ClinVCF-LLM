# ClinVCF-LLM

This repository contains the main three-stage training and evaluation pipeline for ClinVCF-LLM. It includes family-stratified initialization, frozen full-pool rank-boundary mining, complete-recovery refinement, checkpoint inference, and the Complete@K/complete-MRR evaluation used by the paper. Ablation experiments, baseline adapters, plotting utilities, disease-transfer experiments, and internal scheduling scripts are intentionally excluded.

## Environment

The recorded environment used Python 3.9, PyTorch 2.4.1, Transformers 4.55.0, and PEFT 0.17.0. The main experiments used two NVIDIA A100 GPUs.

```bash
conda create -n clinvcf python=3.9 -y
conda activate clinvcf
pip install -r requirements.txt
```

If the CUDA build provided by the default PyTorch index does not match the local driver, install the appropriate PyTorch 2.4.1 build first and then install the remaining requirements.

## Qwen3-8B

Download the official [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) checkpoint into the relative path expected by the configuration files:

```bash
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
```

The current Hugging Face CLI syntax is documented in the [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download). The code loads the local directory and does not download the backbone during training.

## Data layout

Data are not included. Place authorized JSONL inputs under the following relative layout:

```text
data/
├── raw/
│   ├── train/
│   │   ├── lv12.jsonl
│   │   ├── clean_positive.jsonl
│   │   ├── LN_negative.jsonl
│   │   ├── VUS_negative.jsonl
│   │   └── family/
│   │       └── <family_id>.jsonl
│   ├── val/
│   │   └── family/
│   │       └── <family_id>.jsonl
│   └── test/
│       └── family/
│           └── <family_id>.jsonl
└── processed/
    └── stage1/
```

Each line is one candidate record. The required identifiers are `family_id`, `patient_id`, and `patient_has_variant`. Candidate evidence is stored in `variant`, patient evidence in `phenotype`, and family evidence in the carrier/zygosity fields and optional `family_members` list. Training and labeled evaluation records use `labels.is_pathogenic` with `positive` or `negative`, and `labels.compound_candidate` with a numeric value; values greater than or equal to 2 form the auxiliary positive class.

A minimal record shape is:

```json
{
  "family_id": "family_001",
  "patient_id": "patient_001",
  "patient_has_variant": "yes",
  "patient_Zygosity": "het",
  "father_has_variant": "no",
  "mother_has_variant": "yes",
  "variant": {
    "gene": "GENE1",
    "transcript": "NM_000000.1",
    "hgvs_c": "c.1A>G",
    "hgvs_p": "p.M1V",
    "variant_name": "NM_000000.1:c.1A>G(p.M1V)",
    "disease_inheritance": "Example disease/AR",
    "function": "missense",
    "clinvar_significance": "Uncertain significance"
  },
  "phenotype": {
    "sex": "female",
    "age_on_test": "10",
    "hpo_cn": "HP:0000001",
    "typical": "clinical summary",
    "free_text": "clinical description"
  },
  "family_members": [],
  "labels": {
    "is_pathogenic": "negative",
    "compound_candidate": 0
  }
}
```

`lv12.jsonl` supplies all retained high-value records. The three background files must contain only diagnostic-negative records. `train/family` must contain the complete training candidate pool, with one top-level JSONL file per family. Training, validation, and test family sets must be disjoint.

## Main pipeline

Run the full workflow from the repository root:

```bash
bash scripts/run_all.sh
```

The default configuration uses physical GPUs 0 and 1. To use another pair:

```bash
CUDA_VISIBLE_DEVICES=2,3 NPROC_PER_NODE=2 bash scripts/run_all.sh
```

The stages can also be run separately:

```bash
bash scripts/prepare_data.sh
bash scripts/run_stage1.sh
bash scripts/run_stage2.sh
bash scripts/run_stage3.sh
bash scripts/predict.sh
bash scripts/evaluate.sh
```

Stage 1 retains all high-value records and samples 15% of ordinary diagnostic-negative records independently within each family. It trains the Qwen3-8B LoRA ranker with the diagnostic and compound-heterozygosity candidate objectives only. Stage 2 freezes the best Stage-1 checkpoint, scores the complete training pool, and selects boundary-relevant candidates together with a small replay set. Stage 3 initializes from the Stage-1 checkpoint and applies the candidate stream and the B3 smooth dual-anchor family stream.

## Outputs

```text
outputs/
├── stage1/
│   └── best/
├── stage2/
│   ├── index/
│   └── selection/
│       └── selected_records.jsonl
├── stage3/
│   └── best/
└── predictions/
    ├── test.jsonl
    └── test_metrics.json
```

The evaluator reports candidate diagnostics together with family-level recovery metrics. The paper endpoints are Complete@1, Complete@3, Complete@5, Complete@10, and complete MRR. Ties use the final position occupied by the tied score block.

## Configuration

The paper-aligned settings are stored in `configs/stage1.yaml`, `configs/stage2.yaml`, and `configs/stage3.yaml`. All repository paths are relative. CLI values can be overridden without editing a configuration file:

```bash
torchrun --standalone --nproc_per_node=2 cli/train_stage1.py \
  --config configs/stage1.yaml \
  --set seed=42 \
  --set output_dir=outputs/stage1_seed42
```

Do not mix Stage-2 selections and Stage-3 training runs from different Stage-1 checkpoints. The saved provenance metadata is checked before refinement.
