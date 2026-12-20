<div align="center">

<h1>Future Policy Approximation<br><sub>for Offline Reinforcement Learning in LLM Reasoning</sub></h1>

Minjae Oh, Yunho Choi, Dongmin Choi, Yohan Jo<br>
TMLR 2026

[arXiv](https://arxiv.org/abs/2509.19893) | [BibTeX](#citation)

</div>

In offline RL on reasoning trajectories, correct and incorrect solutions share many
tokens, so updates from incorrect trajectories also suppress tokens that correct ones
need. FPA weights each gradient by an estimate of the future policy, obtained by
extrapolating the current policy away from the reference model.

The code lives in `contextualai-fpa/` and is built on [HALOs](https://github.com/ContextualAI/HALOs).

## Setup

```bash
cd contextualai-fpa
uv venv && uv pip install -e .            # or: pip install -e .
uv pip install -e ".[flash-attn]"         # optional
```

Scripts use `contextualai-fpa/.venv` when it exists.

## Data

Training data is feedback on the model's own samples, using MATH training set.

```bash
cd contextualai-fpa

# 1. sample 8 solutions per training question with vLLM
GPU_DEVICES=0 bash scripts/sample.sh Qwen/Qwen2.5-Math-7B 8
#    -> outputs/solved/<model>/train_samples/hendrycks_MATH_train_samples.json

# 2. grade the samples and build correct/incorrect pairs
python HALOs/score.py outputs/solved/<model>/train_samples/hendrycks_MATH_train_samples.json \
  --pairwise --output_dir HALOs/data
#    -> HALOs/data/hendrycks_MATH_train_samples_pairwise_feedback.json

# 3. (optional) turn the pairs into binary feedback
python HALOs/data/binarize_pairwise.py <pairwise_feedback.json> <binary_feedback.json>
```

`off_rl` and `fpa` accept both the pairwise and the binary file.

Evaluation sets are not included. Each is a JSON list of entries with a `question` and an
`answer` field, placed in `HALOs/eval_data/` (see [Evaluation](#evaluation)).

## Training

```bash
cd contextualai-fpa
GPU_DEVICES=0,1 bash scripts/train.sh fpa 5e-6 1     # <loss> <lr> <fpa_lambda>
```

Model and batch settings are variables at the top of `scripts/train.sh`; set `DATASETS=[<path>]` to use another feedback file.
The effective batch size is `model.batch_size × model.gradient_accumulation_steps` (64 by default in the script).
The equivalent direct command:

```bash
cd contextualai-fpa/HALOs
accelerate launch --config_file accelerate_config/fsdp_2gpu.yaml launch.py \
  loss=fpa model=qwen exp_name=<exp_name> datasets=[<path/to/feedback.json>] \
  ++cache_dir=../outputs/ckpt ++model.name_or_path=<model> ++lr=5e-6 ++loss.fpa_lambda=1
```

Losses (`HALOs/config/loss/`): `fpa`, `off_rl`, `rpo`, `dpop`, `apo`, `dpo`, `kto`, `simpo`, `ipo`, `sft`, `csft`.

`fpa` options, set with `++loss.<option>=<value>`:

| Option | Values |
|---|---|
| `fpa_lambda` | extrapolation strength |
| `extrapolation` | `logit` or `logprob` |
| `extrapolate_correct`, `extrapolate_incorrect` | `true` / `false` |
| `negative_scale` | reward magnitude for incorrect responses |

As a starting point we recommend `fpa_lambda` of 1 or 2, a learning rate between 1e-6 and 1e-5,
and an effective batch size of 64.

<details>
<summary>Settings used in the paper</summary>

| Setting | Value |
| --- | --- |
| Optimizer | AdamW (β₁ = 0.9, β₂ = 0.999) |
| Peak learning rate | {5, 3, 1, 0.5} × 10⁻⁶, cosine decay to 10% of peak |
| Warmup | 150 steps |
| Max gradient norm | 10 |
| Max epochs | 3 |
| Batch size | 64 |
| Precision | bfloat16 |
| Max generation length | 2,048 |
| Seed | 42 |

| Method | Setting (Qwen3-4B-Base) |
| --- | --- |
| FPA | λ = 2 (λ = 1 for the other models) |
| Off-RL | lr 5 × 10⁻⁶ |
| DPO | lr 5 × 10⁻⁶, β = 0.1 |
| RPO | α = 1 |
| DPOP | λ = 50 |
| KTO | β = 0.05, λ_w = λ_l = 1 |
| A\*-PO | β₂ = 10⁻³ |

</details>

## Evaluation

```bash
cd contextualai-fpa
GPU_DEVICES=0 bash scripts/eval.sh outputs/ckpt/<exp_name>/FINAL 8 "gsm8k math500"   # <checkpoint> <samples per prompt> <datasets>
```

`eval.sh` calls `HALOs/eval.py`, which samples with vLLM (`train/sample.py`) and grades with
`HALOs/score.py`. The final `\boxed{}` answer is extracted and compared with the reference by the
math parsing code in `HALOs/train/math_parsingutil.py` (`extract_answer`, `check_equivalence`).
Scores are written next to the samples as Pass@k and majority-vote accuracy.

Available math benchmarks (`--datasets <key> ...`, or `all`):

| Benchmark | Key |
| --- | --- |
| GSM8K | `gsm8k` |
| MATH, MATH500 | `math`, `math500` |
| MATH-P (MATH-Perturb) | `mathphard`, `mathpeasy` |
| GaoKao 2023 En | `gaokao2023en` |
| OlympiadBench | `olympiadbench` |
| AMC | `amc23`, `amc24` |
| AIME | `aime2024`, `aime2025`, `aime2026` |
| CollegeMath | `collegemath` |
| Omni-MATH | `omni` |

Each key reads `HALOs/eval_data/<name>_test.json`; the file names are listed in `DATASET_REGISTRY`
in `HALOs/eval.py`.

Code generation: `scripts/run_code_benchmarks.sh <model-path> <output-dir>` runs HumanEval+ and
MBPP+ (EvalPlus) and LiveCodeBench (release v6) after `scripts/setup_code_eval_tools.sh`;
`scripts/run_code_eval_base.sh` and `scripts/run_code_eval_trained.sh` evaluate on TACO.

## Results

FPA improves over Off-RL on all three models; on Qwen3-4B-Base the average Pass@1 over seven
math benchmarks rises from 46.26 to 51.77.

<details>
<summary>Pass@1 accuracy (%) on math reasoning benchmarks</summary>

The best result in each model block is in bold.

| Method | GSM8K | MATH500 | MATH-P | GaoKao | Olym. | AMC | AIME | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Qwen3-4B-Base* | | | | | | | | |
| Base | 75.52 | 56.83 | 33.18 | 43.96 | 25.40 | 29.78 | 6.60 | 38.75 |
| SFT | 81.30 | 58.75 | 34.57 | 46.72 | 26.35 | 31.18 | 6.67 | 40.79 |
| DPO | 85.05 | 69.35 | 43.66 | 55.13 | 32.76 | 39.39 | 9.58 | 47.85 |
| RPO | 88.61 | 64.70 | 38.98 | 52.37 | 30.37 | 33.54 | 8.50 | 45.30 |
| DPOP | 82.30 | 64.88 | 41.46 | 51.36 | 30.06 | 35.60 | 8.92 | 44.94 |
| KTO | 86.50 | 67.60 | 40.24 | 53.44 | 31.44 | 36.40 | 7.99 | 46.23 |
| A\*-PO | 86.65 | 63.82 | 42.57 | 48.12 | 31.40 | 33.30 | 7.88 | 44.82 |
| Off-RL | 86.80 | 66.70 | 41.42 | 52.76 | 30.72 | 36.91 | 8.50 | 46.26 |
| **w/ FPA** | **91.60** | **74.50** | **48.40** | **59.60** | **35.40** | **42.80** | **10.10** | **51.77** |
| *Qwen2.5-Math-7B* | | | | | | | | |
| Base | 77.17 | 63.65 | 39.79 | 47.73 | 28.96 | 36.79 | 10.80 | 43.56 |
| SFT | 80.75 | 66.80 | 40.08 | 50.88 | 30.63 | 40.76 | 10.21 | 45.73 |
| DPO | 82.25 | 67.90 | 38.06 | 49.97 | 29.33 | 40.01 | 11.56 | 45.58 |
| RPO | 81.97 | 68.73 | 38.37 | 50.36 | 28.76 | 40.71 | 10.63 | 45.65 |
| DPOP | 81.58 | 68.50 | 43.23 | 51.85 | 30.87 | 40.30 | **13.75** | 47.15 |
| KTO | 82.20 | 68.60 | 38.37 | 52.21 | 29.09 | **43.09** | 10.97 | 46.36 |
| A\*-PO | 79.75 | 67.80 | 42.30 | 50.29 | 32.17 | 38.85 | 10.90 | 46.01 |
| Off-RL | 80.39 | 68.73 | 43.91 | 53.05 | 31.72 | 41.99 | 11.84 | 47.38 |
| **w/ FPA** | **83.95** | **72.55** | **44.58** | **56.07** | **33.50** | 42.32 | 12.74 | **49.39** |
| *Llama-3.2-3B-Instruct* | | | | | | | | |
| Base | 77.52 | 43.20 | 20.88 | 32.99 | 13.80 | 16.34 | 2.71 | 29.63 |
| SFT | 76.63 | 42.62 | 20.57 | 31.37 | 13.13 | 16.19 | 2.22 | 28.96 |
| DPO | 78.27 | 44.22 | 21.28 | 32.53 | 13.96 | 15.56 | 1.81 | 29.66 |
| RPO | 78.24 | 44.20 | 21.42 | 32.95 | 13.50 | 14.86 | 1.25 | 29.49 |
| DPOP | 71.95 | 33.32 | 19.76 | 27.27 | 7.93 | 12.29 | **2.74** | 25.04 |
| KTO | 77.03 | 43.70 | 21.24 | 32.60 | 13.96 | 14.78 | 1.95 | 29.32 |
| A\*-PO | 77.22 | 43.82 | **21.55** | 33.18 | 13.44 | 16.15 | 2.12 | 29.64 |
| Off-RL | 78.75 | 43.75 | 21.13 | 33.90 | 13.72 | 14.14 | 2.29 | 29.67 |
| **w/ FPA** | **80.54** | **46.02** | 20.70 | **34.16** | **14.13** | **18.37** | 2.08 | **30.86** |

See the [paper](https://arxiv.org/abs/2509.19893) for the full results, including the code-generation benchmarks.
</details>

## Citation

```bibtex
@article{oh2026fpa,
  title   = {Future Policy Approximation for Offline Reinforcement Learning in {LLM} Reasoning},
  author  = {Oh, Minjae and Choi, Yunho and Choi, Dongmin and Jo, Yohan},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://arxiv.org/abs/2509.19893}
}
```

## License

[Apache-2.0](LICENSE) covers the code in this repository.
The training framework is derived from [HALOs](https://github.com/ContextualAI/HALOs) (Apache-2.0);
files taken from it keep the Contextual AI copyright notice and are marked as modified.
