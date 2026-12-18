<p align="center">
  <img src="figure/banner.png" alt="Learning Better Reasoning for Generative Recommendation with Semantic IDs" width="100%">
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2609.29973"><img src="https://img.shields.io/badge/Paper-arXiv%202609.29973-b31b1b.svg" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/mengdanzhu/evo-rec"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-evo--rec-yellow.svg" alt="Dataset"></a>
  <a href="https://huggingface.co/mengdanzhu/evo-rec"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-evo--rec-yellow.svg" alt="Model"></a>
  <a href="https://github.com/mengdanzhu/evo-rec"><img src="https://img.shields.io/badge/Code-GitHub-181717.svg?logo=github" alt="Code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

This is the official repository for the paper: **"Learning Better Reasoning for
Generative Recommendation with Semantic IDs"**.

In the paper, we propose **Evo-Rec**, which evolves to select the chain-of-thought with
the highest measured predictive utility, then enhances the reasoning policy with
ranking-aware reinforcement learning.

> **Three stages training**: (1) *SID–language alignment SFT* over 8 complementary tasks →
> (2) *Best-of-N rejection sampling SFT* that keeps the highest-utility
> chain-of-thought per history → (3) *ranking-aware GRPO* whose reward is the
> NDCG@10 of the ground-truth SID under trie-constrained beam search.
> 
> **Evaluation**: the model drafts its reasoning, then beam search
> (B=10) over a prefix trie decodes a catalog-valid SID.

<p align="center">
  <img src="figure/main.png" alt="Evo-Rec three-stage pipeline" width="100%">
</p>

---

## Install Requirements

```bash
cd evo-rec
pip install -r requirements.txt
```

## Data

Three Amazon Review categories. `CATEGORY` selects the domain in every script.

| `CATEGORY` | Paper name | #Items | #Train | #Val | #Test |
|---|---|---:|---:|---:|---:|
| `Video_Games` | Games | 3,858 | 49,133 | 6,142 | 6,142 |
| `Office_Products` | Office | 3,459 | 38,924 | 4,866 | 4,866 |
| `Industrial_and_Scientific` | Industrial | 3,686 | 36,259 | 4,532 | 4,533 |

The data is on the Hugging Face Hub at
[`mengdanzhu/evo-rec`](https://huggingface.co/datasets/mengdanzhu/evo-rec), and
nothing has to be downloaded by hand: the first time a table is needed,
[`data_io.py`](data_io.py) downloads it from the Hub into the same path under
`./data/`, and later runs use the local copy. Each table is a directory of
`*.parquet` shards, read in sorted filename order and concatenated. Delete
`.cache/huggingface/evorec` to check the local copies against the Hub again.

```text
data/
├── general_reasoning/                    # Stage 1                                     [Hub]
└── <CATEGORY>/
    ├── catalog/                          # SID vocabulary, titles, trie                [Hub]
    ├── seqrec/
    │   ├── test/                         # Evaluation                                  [Hub]
    │   └── {train,validation}/           # Stages 1-3                                  [Hub]
    ├── reasoning/                        # Stage-1 narratives, best-of-N CoT (Stage 2) [Hub]
    ├── cot/sample_1..5/                  # Step 2 generates this                       [./data]
    └── rl/                               # Step 5 writes this                          [./data]
```


### Checkpoints

The final Stage-3 checkpoint of each category is in the Hub model repo
[`mengdanzhu/evo-rec`](https://huggingface.co/mengdanzhu/evo-rec), under
`<CATEGORY>/stage3/final`. The first evaluation that uses it
downloads it into `./checkpoint/<CATEGORY>/stage3/final`; later runs use the
local copy.


## Evaluation

Metrics are Recall@K and NDCG@K for K ∈ {5, 10} under full-item ranking.

```bash
CATEGORY=Video_Games \
MODEL=./checkpoint/Video_Games/stage3/final \
bash evaluation/run_eval.sh
```

If `./checkpoint/<CATEGORY>/stage3/final` has not been downloaded yet, it is
downloaded from the Hub first; any other `MODEL` path is used as is. The script
runs one worker per GPU in `CUDA_LIST` (default `0 1 2 3 4 5 6 7`). On a machine
with fewer GPUs, list only the GPUs it has, e.g. `CUDA_LIST="0 1 2 3"`;
otherwise the extra workers fail and the metrics cover only part of the test
split.

## Training Pipeline

Steps 1, 3 and 4 log to Weights & Biases, so export a key once before starting. Steps 1 and 3 also honour `REPORT_TO=none` to train without it.

```bash
export WANDB_API_KEY=...
```

### Step 1: SID-language alignment SFT

```bash
bash stage1_sid_alignment/sft_Qwen3_enrich.sh Video_Games
# no argument = all three categories in sequence
```


### Step 2: Generate the K=5 teacher CoT samples

> Steps 2–4 can be skipped: the released `reasoning` table already holds the
> best-of-N selection. See [Stage 2 from the released best-of-N CoT](#stage-2-from-the-released-best-of-n-cot).

Run [`stage2_bon_sft/prompts/prompt.txt`](stage2_bon_sft/prompts/prompt.txt) K × per training row (K=5), at non-zero temperature so the samples differ. Write sample *k* to `./data/<CATEGORY>/cot/sample_<k>/` as parquet — only column `reasoning_path` is newly generated by the teacher's reasoning CoT.

### Step 3: Train the frozen CoT scorer

Single-CoT SFT on `sample_1`. The resulting model is frozen and used only to score candidates in Step 4.

```bash
CATEGORY=Video_Games bash stage2_bon_sft/sft_reasoning_activation.sh
```

Writes `checkpoint/<CATEGORY>/stage2_scorer/final_checkpoint`. 

### Step 4: Best-of-N rejection sampling SFT

One command chains score → select → train → eval:

```bash
CATEGORY=Video_Games bash stage2_bon_sft/run_best_of_n.sh
```

### Stage 2 from the released best-of-N CoT

In the released `reasoning` table, `reasoning_path` holds the best-of-N
chain of thought of each training row, and is empty for the rows where no
candidate had Δ = log p(y\*|h, z) − log p(y\*|h) > 0. Stage 2 can train on it
directly, with the recipe of the training step of `run_best_of_n.sh`; empty
rows are skipped:

```bash
PYTHONPATH=$PWD COT_REASONING_DIR=./data/Video_Games/reasoning \
deepspeed --num_gpus 8 stage2_bon_sft/train_stage2.py \
  --base_model ./checkpoint/Video_Games/stage1/final_checkpoint \
  --category Video_Games --output_dir ./checkpoint/Video_Games/stage2 \
  --micro_batch_size 9 --num_epochs 1 --learning_rate 1e-5 --cutoff_len 1024 \
  --zero_stage 2 --dtype bf16 --report_to none --deepspeed
```


### Step 5: Ranking-aware GRPO

```bash
python stage3_rl/create_reasoning_rl_data.py --category Video_Games
CATEGORY=Video_Games bash stage3_rl/RL_training_script_no_kl.sh
```

### Step 6: Merge the FSDP checkpoints

Stage-3 saves sharded FSDP actors; evaluation needs a single-card HF model.

```bash
CATEGORY=Video_Games bash stage3_rl/merge_fsdp_ckpt_ALL.sh
# or one checkpoint:
bash stage3_rl/merge_fsdp_ckpt.sh ./checkpoint/Video_Games/stage3/global_step_300/actor
```

Each produces a sibling `actor_merged/` directory.

## Citation

If you find our work useful, please consider giving this repository a star and citing our paper:

```bibtex
@article{EvoRec,
  title={Learning Better Reasoning for Generative Recommendation with Semantic IDs},
  author={Mengdan Zhu and Yufan Zhao and Sophie Di and Yao Zhao and Tao Di and Yulan Yan and Sridhar Iyer and Liang Zhao},
  journal={arXiv preprint arXiv:2609.29973},
  year={2026}
}
```

## Acknowledgement

This repo is built upon [SidReasoner](https://github.com/HappyPointer/SIDReasoner). 
