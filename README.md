# FPA

Official repository for **Future Policy Approximation for Offline Reinforcement Learning in LLM Reasoning**.

**Accepted to Transactions on Machine Learning Research (TMLR), 2026.**

[Paper](https://arxiv.org/abs/2509.19893) · [Citation](#citation)

> **Code coming soon.** For details, please refer to the [paper](https://arxiv.org/abs/2509.19893).

## TL;DR

In long reasoning trajectories, correct and incorrect solutions share many tokens, so offline policy-gradient updates from incorrect trajectories also suppress tokens that correct ones need (*gradient entanglement*). **FPA** weights gradients by an estimate of the *future* policy, obtained by extrapolating in logit space, instead of the current policy. Across three models, seven math reasoning benchmarks and three code-generation benchmarks, FPA improves over DPO, RPO, KTO and vanilla offline RL, and matches GRPO and DAPO at a fraction of the GPU hours.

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
