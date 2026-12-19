# Prism

**An experimental laboratory for understanding AI systems.**

Prism separates observable behaviour from internal mechanisms. Its objective is not to rank models, but to design repeatable experiments, intervene on computational mechanisms and measure what changes.

## Quickstart

Python 3.10+; no model downloads or API key needed for the offline control.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
prism-lab recall --out results/my-recall
```

Experiment 001 trains a toy attention head using NumPy and explores how retrieval accuracy and target attention probability change with training steps and context size. A deliberately changed query and a clean-attention patch provide a positive control. This is **not** a full transformer or an LLM; it is a calibrated laboratory instrument.

See [measured results](results/recall/report.md), [protocol](experiments/001-associative-recall.md), and the CSV and manifest in `results/recall/`.

## Experiment 002 — Pythia checkpoint arithmetic

```bash
python -m pip install -e '.[hf]'
python -m prism.pythia --device cpu
# On Apple Silicon, try:
python -m prism.pythia --device mps
# To use the 1B model:
python -m prism.pythia --model EleutherAI/pythia-1b --device mps
```

Requires access to Hugging Face checkpoint weights and sufficient memory. CPU is the portable fallback; MPS and model downloads have not been exercised in the initial build. The 410M model is the default to keep iteration inexpensive. Each checkpoint is loaded sequentially in float32 for interpretability. The first real-model run must be reviewed for tokenizer compatibility and actual checkpoint availability. Use `--offline` only after the relevant weights/configs are cached.

The protocol evaluates restricted next-token arithmetic accuracy and a one-pair, last-position block-output intervention. See [experiment 002](experiments/002-pythia-arithmetic.md). No Pythia results are bundled because the initial environment has no PyTorch or Transformers installation.

## Roadmap

- [x] Reproducible control experiment with numeric gradient check
- [x] Optional Pythia evaluation protocol (implementation pending runtime verification)
- [ ] Validate experiment 002 on the Mac Studio and expand to 154 checkpoints
- [ ] Matched-pair arithmetic datasets with held-out templates and multi-digit scoring
- [ ] Activation patching across token positions and examples; random/mean/identity controls
- [ ] Pythia learning curves across model sizes and training checkpoints
- [ ] Gemma Scope feature analysis; Qwen / GPT-OSS reasoning and expert routing
- [ ] Cross-provider behavioural perturbations and agent error correlation
- [ ] Cost–reliability optimiser

## Scientific policy

A benchmark is not a causal explanation. A successful patch is not proof that the patched component is necessary. A failed patch is not proof that the component is irrelevant. Record seeds, prompts, model revisions, versions, raw observations, limitations and interventions. Label simulated results explicitly. Treat repeated prompts and shared training seeds as dependent observations. Do not call restricted-choice scores general arithmetic accuracy.

Research software; not intended for production use.
