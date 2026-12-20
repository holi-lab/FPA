<div align="center">

# Future Policy Approximation
### for Offline Reinforcement Learning in LLM Reasoning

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

Training data is a JSON file of feedback on model samples, either binary
(one labelled response per entry) or pairwise (a preferred and a rejected response).
`off_rl` and `fpa` accept both.

```bash
cd contextualai-fpa
bash scripts/sample.sh <model> <num_samples>       # sample solutions on the training set
python HALOs/score.py <samples.json> --pairwise     # score the samples and write the feedback file
```

Math evaluation sets are read from `HALOs/eval_data/<name>_test.json` (not included).

## Training

```bash
cd contextualai-fpa
GPU_DEVICES=0,1 bash scripts/train.sh fpa 5e-6 1     # <loss> <lr> <fpa_lambda>
```

Model, dataset and batch settings are variables at the top of `scripts/train.sh`.
The effective batch size is `model.batch_size × model.gradient_accumulation_steps` (32 by default in the script).
The equivalent direct command:

```bash
cd contextualai-fpa/HALOs
accelerate launch --config_file accelerate_config/fsdp_2gpu.yaml launch.py \
  loss=fpa model=qwen exp_name=<exp_name> datasets=[<path/to/feedback.json>] \
  ++cache_dir=../outputs/ckpt ++model.name_or_path=<model> ++lr=5e-6 ++loss.fpa_lambda=1
```

Losses (`HALOs/config/loss/`): `fpa`, `off_rl`, `rpo`, `dpop`, `dpo`, `kto`, `simpo`, `ipo`, `sft`, `csft`.

`fpa` options, set with `++loss.<option>=<value>`:

| Option | Values |
|---|---|
| `fpa_lambda` | extrapolation strength |
| `extrapolation` | `logit` or `logprob` |
| `extrapolate_correct`, `extrapolate_incorrect` | `true` / `false` |
| `negative_scale` | reward magnitude for incorrect responses |

As a starting point we recommend `fpa_lambda` of 1 or 2, a learning rate between 1e-6 and 1e-5,
and an effective batch size of 32 or 64. See the [paper](https://arxiv.org/abs/2509.19893) for the full
settings and results.

## Evaluation

```bash
cd contextualai-fpa
GPU_DEVICES=0 bash scripts/eval.sh outputs/ckpt/<exp_name>/FINAL 8 "gsm8k math500"   # <checkpoint> <samples per prompt> <datasets>
```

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
