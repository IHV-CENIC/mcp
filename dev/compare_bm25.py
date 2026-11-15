"""Compare two BM25 implementations across seeded corpora and boundary queries."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from types import ModuleType


def load_source(name: str, path: Path) -> ModuleType:
    """Load a trusted local implementation without creating source or bytecode files."""
    module = ModuleType(name)
    module.__file__ = str(path.resolve())
    sys.modules[name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def compare(before: ModuleType, after: ModuleType, *, seed: int) -> int:
    """Require equal index statistics and ranked results for the regression corpus."""
    rng = random.Random(seed)
    comparisons = 0
    for size in range(51):
        texts = [
            " ".join(
                rng.choices(["soil", "SOIL", "water", "leaf", "42", "?!"], k=rng.randrange(20))
            )
            for _ in range(size)
        ]
        for k1, b in [(1.5, 0.75), (0, 0), (2, 1)]:
            indexes = [
                module.BM25Index(
                    [module.BM25Doc(str(i % 3), "", "", text) for i, text in enumerate(texts)],
                    k1=k1,
                    b=b,
                )
                for module in (before, after)
            ]
            for attr in ("_postings", "_idf", "_doc_len", "_avgdl"):
                if getattr(indexes[0], attr) != getattr(indexes[1], attr):
                    raise ValueError(f"Index differs: size={size}, k1={k1}, b={b}, {attr}")
            for query in ("", "?!", "soil", "soil soil water", "42 leaf", "unknown"):
                for limit in (-1, 0, 1, 20, 100):
                    results = [
                        [
                            (doc.id, doc.text, score)
                            for doc, score in idx.search(query, limit=limit)
                        ]
                        for idx in indexes
                    ]
                    if results[0] != results[1]:
                        raise ValueError(
                            f"Search differs: size={size}, k1={k1}, b={b}, "
                            f"query={query!r}, limit={limit}"
                        )
                    comparisons += 1
    return comparisons


def main(argv: list[str] | None = None) -> int:
    """Compare trusted source files without depending on a historical Git checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Trusted baseline Python source")
    parser.add_argument("after", type=Path, help="Trusted candidate Python source")
    parser.add_argument("--seed", type=int, default=198)
    args = parser.parse_args(argv)
    names = ("_ihv_bm25_comparison_before", "_ihv_bm25_comparison_after")
    try:
        before = load_source(names[0], args.before)
        after = load_source(names[1], args.after)
        count = compare(before, after, seed=args.seed)
    finally:
        for name in names:
            sys.modules.pop(name, None)
    print(f"{count} search comparisons passed; index statistics match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
