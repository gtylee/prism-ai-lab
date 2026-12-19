import argparse
from .experiment import run


def main():
    p = argparse.ArgumentParser(description="Prism research lab")
    sub = p.add_subparsers(dest="command", required=True)
    recall = sub.add_parser("recall", help="train and inspect the offline attention control")
    recall.add_argument("--out", default="results/recall")
    recall.add_argument("--seed", type=int, default=42)
    recall.add_argument("--seeds", type=int, default=3)
    recall.add_argument("--n-eval", type=int, default=512)
    recall.add_argument("--steps", type=int, default=1000)
    a = p.parse_args()
    if a.command == "recall":
        run(a.out, a.seed, a.n_eval, a.steps, a.seeds)
        print(f"Results saved to {a.out}")
