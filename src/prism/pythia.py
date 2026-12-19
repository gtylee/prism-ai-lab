"""Pythia checkpoint arithmetic: controlled-choice, not free-generation accuracy."""
import argparse
import csv
import json
from pathlib import Path


def cases():
    for a in range(10):
        for b in range(10-a):
            for variant, prompt in (
                ("canonical", f"{a} + {b} ="),
                ("reversed", f"{b} + {a} ="),
                ("distractor", f"Label: blue.\n{a} + {b} ="),
            ):
                yield a, b, variant, prompt


def candidate_ids(tokenizer, prompt):
    base = tokenizer.encode(prompt, add_special_tokens=False)
    ids = []
    for digit in range(10):
        full = tokenizer.encode(prompt + f" {digit}", add_special_tokens=False)
        if full[:-1] != base or len(full) != len(base)+1:
            raise ValueError(f"Candidate requires a stable single-token extension: {prompt!r}")
        ids.append(full[-1])
    if len(set(ids)) != 10:
        raise ValueError("Candidates are not distinct")
    return base, ids


def run(model_id, revisions, device, out, offline=False):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records, patches, metadata = [], [], []
    for revision in revisions:
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=offline,
                                            trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, local_files_only=offline, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.float32).to(device).eval()
        metadata.append({"revision": revision, "commit": getattr(model.config, "_commit_hash", None)})
        def input_ids(prompt):
            seq, digits = candidate_ids(tok, prompt)
            return torch.tensor([seq], device=device), digits

        with torch.inference_mode():
            for a, b, variant, prompt in cases():
                t, digits = input_ids(prompt)
                logits = model(t, use_cache=False).logits[0, -1].float()
                subset = logits[digits]
                probabilities = subset.softmax(0)
                records.append({"revision": revision, "a": a, "b": b, "variant": variant,
                                "prompt": prompt, "truth": a+b,
                                "predicted_digit": int(subset.argmax().item()),
                                "conditional_digit_probability": float(probabilities[a+b].item()),
                                "absolute_token_probability": float(logits.softmax(0)[digits[a+b]].item())})

            # One matched pair, exploratory intervention, not statistical evidence.
            clean, clean_digits = input_ids("2 + 3 =")
            corrupt, corrupt_digits = input_ids("2 + 4 =")
            if clean.shape != corrupt.shape or clean_digits != corrupt_digits:
                raise ValueError("Patch requires token-aligned prompts and identical answer tokens")
            layers = model.gpt_neox.layers
            clean_out = model(clean, use_cache=False)
            corrupt_out = model(corrupt, use_cache=False)
            def margin(logits):
                return float((logits[0, -1, clean_digits[5]] - logits[0, -1, clean_digits[6]]).item())
            clean_margin = margin(clean_out.logits)
            corrupt_margin = margin(corrupt_out.logits)
            # Capture each block output directly; HF hidden_states may include final normalization.
            for index, layer in enumerate(layers):
                capture = []
                def save(_m, _i, output):
                    h = output[0] if isinstance(output, tuple) else output
                    capture.append(h[:, -1, :].clone())
                handle = layer.register_forward_hook(save)
                try:
                    model(clean, use_cache=False)
                finally:
                    handle.remove()
                def patch(_m, _i, output):
                    h = output[0] if isinstance(output, tuple) else output
                    h = h.clone()
                    h[:, -1, :] = capture[0]
                    return (h, *output[1:]) if isinstance(output, tuple) else h
                handle = layer.register_forward_hook(patch)
                try:
                    patched = model(corrupt, use_cache=False)
                finally:
                    handle.remove()
                patches.append({"revision": revision, "layer": index,
                                "clean_margin_5_vs_6": clean_margin,
                                "corrupt_margin_5_vs_6": corrupt_margin,
                                "patched_margin_5_vs_6": margin(patched.logits)})
        del clean_out, corrupt_out, patched, model
        if device == "mps":
            torch.mps.empty_cache()
        elif device.startswith("cuda"):
            torch.cuda.empty_cache()
    for name, rows in (("arithmetic.csv", records), ("patch.csv", patches)):
        with (out/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = []
    for revision in revisions:
        for variant in ("canonical", "reversed", "distractor"):
            group = [r for r in records if r["revision"] == revision and r["variant"] == variant]
            summary.append({"revision": revision, "variant": variant, "n": len(group),
                            "restricted_choice_accuracy": sum(r["truth"] == r["predicted_digit"] for r in group)/len(group)})
    (out/"manifest.json").write_text(json.dumps({"experiment": "002-pythia-arithmetic",
        "model": model_id, "checkpoints": metadata, "torch": torch.__version__,
        "transformers": transformers.__version__, "device": device,
        "precision": "float32", "summary": summary,
        "limitations": "Restricted digit selection, not generated answer accuracy; reversed pairs overlap; single exploratory patch pair."}, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="EleutherAI/pythia-410m")
    p.add_argument("--revisions", nargs="+", default=["step1000", "step10000", "step143000"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/pythia")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    if len(set(a.revisions)) != len(a.revisions):
        p.error("revisions must be unique")
    run(a.model, a.revisions, a.device, a.out, a.offline)


if __name__ == "__main__":
    main()
