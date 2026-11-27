"""Report whether the staged reference PDFs need indexing."""

from __future__ import annotations

from collections.abc import Sequence
import json

from ihv.index_papers import build_paper_index_parser, build_paper_index_request
from ihv.paper_indexer import check_paper_index


def main(argv: Sequence[str] | None = None) -> int:
    """Print the read-only reference index check as a JSON object."""
    parser = build_paper_index_parser()
    parser.description = "Check staged PDF files and the indexing checkpoint."
    request = build_paper_index_request(parser.parse_args(argv))
    try:
        report = check_paper_index(request)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
