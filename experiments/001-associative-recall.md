# 001 — Train an inspectable attention mechanism

Hypothesis: learned query/key embeddings can retrieve the corresponding value even with more distractors than encountered in training, while attention mass dilutes as distractors increase.

Train a single head with dot-product attention and cross-entropy on the target slot, using unique keys and independently permuted unique values from a vocabulary of 32. Train on 8 slots; evaluate 2, 4, 8, 16, 32. Use three independently initialised seeds; for every seed and context size, draw a fixed set of 512 held-out episodes from a separate random stream. Checkpoints: 0, 10, 50, 100, 250, 500, 1000 updates. No checkpoint selection based on test scores.

Measure exact retrieval, attention assigned to the correct slot, changed-query performance against both original and changed targets, and restoration when patching in the clean attention distribution.

The uniform random-choice baseline is 1 / slots. The untrained head is measured separately. Attention patching is an intentional positive control for the instrument; it is tautological in this setup because values are read directly through attention. Unique values prevent accidental matching. This is not generalisation to unseen vocabulary.
