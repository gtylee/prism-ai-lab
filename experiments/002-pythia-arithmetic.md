# 002 — Arithmetic through training

Question: how do digit-level arithmetic preference and prompt robustness change across pretrained checkpoints? Do last-position residual interventions affect the model's relative preference for correct versus incorrect digits?

Use Pythia 410M by default, followed by 1B. Evaluate all ordered digit pairs with sums from 0 to 9, using canonical, reversed and unrelated-label variants. Validate each digit is a single-token extension under the tokenizer. Score the ten answer token logits, retaining both normalised within-choice probability and full-vocabulary probability. Report per-revision and per-variant scores. Reversed and canonical cases overlap by design; do not treat them as independent samples.

Intervention: compare "2 + 3 =" against "2 + 4 ="; transplant the clean final-position block activation into the corrupted run one block at a time. Compare logit margins for 5 vs 6. This is an exploratory demonstration, not a circuit identification claim. Follow-up: random, identity and unrelated-prompt patch controls; repeat across matched examples and token positions, and report aggregate effects and uncertainty before drawing conclusions.

References:
- https://huggingface.co/EleutherAI/pythia-410m
- https://huggingface.co/EleutherAI/pythia-1b

Status: implementation provided, runtime not validated in the initial environment; no empirical Pythia claim.
