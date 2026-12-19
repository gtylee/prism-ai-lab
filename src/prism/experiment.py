"""Versioned experiment runner; no network or API dependencies."""
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from . import __version__
from .recall import Recall, sample

CHECKPOINTS = (0, 10, 50, 100, 250, 500, 1000)
SLOTS = (2, 4, 8, 16, 32)


def run(out, seed=42, n_eval=512, steps=1000, seeds=3):
    if n_eval < 1 or steps < 1 or seeds < 1:
        raise ValueError("positive sample count, steps and seeds required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(set([s for s in CHECKPOINTS if s <= steps] + [steps]))
    rows = []
    for trial in range(seeds):
        trial_seed = seed + trial
        model = Recall(trial_seed)
        train = np.random.default_rng(trial_seed + 10000)
        tests = {s: sample(np.random.default_rng(trial_seed + 20000 + s), n_eval, s) for s in SLOTS}
        for step in range(steps + 1):
            if step in checkpoints:
                for slots, batch in tests.items():
                    rows.append({"seed": trial_seed, "step": step, "slots": slots,
                                 "n": n_eval, **model.evaluate(batch)})
                np.savez_compressed(out / f"weights_seed{trial_seed}_step{step}.npz",
                                    q=model.q, k=model.k)
            if step < steps:
                model.step(sample(train, 128, 8))
    with (out / "recall.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"experiment": "001-associative-recall", "version": __version__,
                "model": "learned single-head associative recall (not an LLM)",
                "seed": seed, "seeds": seeds, "n_eval_per_cell": n_eval,
                "train_slots": 8, "train_batch": 128, "lr": .8,
                "checkpoints": checkpoints, "test_slots": SLOTS,
                "python": platform.python_version(), "numpy": np.__version__,
                "csv_sha256": hashlib.sha256((out / "recall.csv").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Experiment 001 — Associative recall", "",
             "Measured on a trained toy attention head, not on Pythia or a frontier LLM.", "",
             f"Each cell uses {seeds} training seeds × {n_eval} held-out episodes; entries are means across seeds.",
             "Training uses 8 slots. Evaluation reuses fixed held-out episodes across checkpoints.",
             "The patch restores the clean attention distribution, isolating the value-mixing mechanism by construction.", "",
             "| Step | " + " | ".join(f"{s} slots" for s in SLOTS) + " |",
             "|---:" + "|---:" * len(SLOTS) + "|"]
    for step in checkpoints:
        cells = [np.mean([r["accuracy"] for r in rows if r["step"] == step and r["slots"] == s]) for s in SLOTS]
        lines.append(f"| {step} | " + " | ".join(f"{x:.1%}" for x in cells) + " |")
    lines.extend(["", "## Final checkpoint intervention", "",
                  "| Slots | Clean accuracy | Changed query (original target) | Patched (original target) | Target attention mass |",
                  "|---:|---:|---:|---:|---:|"])
    for s in SLOTS:
        selected = [r for r in rows if r["step"] == steps and r["slots"] == s]
        keys = ["accuracy", "corrupted_accuracy_against_original", "patched_accuracy_against_original", "target_attention"]
        lines.append(f"| {s} | " + " | ".join(f"{np.mean([r[k] for r in selected]):.1%}" for k in keys) + " |")
    lines += ["", "Limitations: explicit key/value pairing, fixed one-hot values and a direct attention readout make this task much easier than language modelling. The patch is a positive control, not evidence of a discovered circuit in an LLM. Held-out episodes draw from the same vocabulary, not unseen keys."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return manifest
