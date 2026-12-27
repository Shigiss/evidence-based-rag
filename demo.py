"""Explore policy retrieval without a server or API key."""

import argparse
from pathlib import Path

from evidence import PolicySearch, load_policies, minilm

EXAMPLES = (
    "How long do we keep repair photos?",
    "Who can authorize a damaged equipment return?",
    "How long do we keep repair photos in Germany?",
    "How long do we keep photos?",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Run one question instead of the examples")
    parser.add_argument("--model-dir", type=Path, help="Local MiniLM snapshot instead of BM25")
    parser.add_argument("--explain", action="store_true", help="Print the top three retrieval scores")
    args = parser.parse_args()
    policies = load_policies(Path(__file__).with_name("policies.jsonl"))
    ranker = minilm(policies, args.model_dir) if args.model_dir else None
    app = PolicySearch(policies, ranker)
    queries = EXAMPLES if args.question is None else [args.question]
    for query in queries:
        result = app.ask(query)
        print(query)
        if args.explain and result.ranking:
            print("  " + "  ".join(f"{key} {score:.3f}" for key, score in result.ranking[:3]))
        print(f"  {result.render()}\n")


if __name__ == "__main__":
    main()
