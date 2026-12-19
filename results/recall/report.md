# Experiment 001 — Associative recall

Measured on a trained toy attention head, not on Pythia or a frontier LLM.

Each cell uses 3 training seeds × 512 held-out episodes; entries are means across seeds.
Training uses 8 slots. Evaluation reuses fixed held-out episodes across checkpoints.
The patch restores the clean attention distribution, isolating the value-mixing mechanism by construction.

| Step | 2 slots | 4 slots | 8 slots | 16 slots | 32 slots |
|---:|---:|---:|---:|---:|---:|
| 0 | 51.0% | 27.3% | 13.3% | 7.1% | 1.6% |
| 10 | 60.8% | 37.8% | 22.3% | 13.0% | 4.5% |
| 50 | 93.9% | 82.7% | 68.4% | 56.8% | 41.8% |
| 100 | 99.4% | 98.8% | 97.3% | 94.0% | 90.1% |
| 250 | 99.9% | 100.0% | 100.0% | 99.8% | 98.5% |
| 500 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 1000 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Final checkpoint intervention

| Slots | Clean accuracy | Changed query (original target) | Patched (original target) | Target attention mass |
|---:|---:|---:|---:|---:|
| 2 | 100.0% | 0.0% | 100.0% | 99.4% |
| 4 | 100.0% | 0.0% | 100.0% | 98.1% |
| 8 | 100.0% | 0.0% | 100.0% | 95.9% |
| 16 | 100.0% | 0.0% | 100.0% | 91.2% |
| 32 | 100.0% | 0.0% | 100.0% | 83.4% |

Limitations: explicit key/value pairing, fixed one-hot values and a direct attention readout make this task much easier than language modelling. The patch is a positive control, not evidence of a discovered circuit in an LLM. Held-out episodes draw from the same vocabulary, not unseen keys.
