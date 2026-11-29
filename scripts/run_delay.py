"""Initial paired reward-delay sweep. Run from the repository root."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from td.delay_experiment import run_policy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--train", type=int, default=25)
    parser.add_argument("--validation", type=int, default=10)
    parser.add_argument("--test", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.05, 0.2])
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths = args.policies or sorted(str(p) for p in Path("q_learning/policies").glob("*.json")
                                   if p.name != "chain_results.json")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for path in paths:
            for seed in args.seeds:
                result = run_policy(path, train=args.train, validation=args.validation,
                                    test=args.test, seed=seed, alphas=args.alpha, gamma=args.gamma)
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                print(result["env"], result["completed"], "done", flush=True)


if __name__ == "__main__":
    main()
