"""Decide whether nightly reference ingestion needs the existing GPU writer."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
import json
from pathlib import Path

from qdrant_client.http.models import CollectionStatus, PayloadSchemaType

from ihv.file_discovery import is_ignored_discovery_path
from ihv.index_papers import build_paper_index_parser, build_paper_index_request
from ihv.paper_indexer import PaperIndexRequest, check_paper_index
from ihv.qdrant_transport import build_qdrant_client


def _read_sync_report(report: Path) -> dict[Path, str]:
    """Read the combined report from a successful rclone dry run."""
    paths: dict[Path, str] = {}
    with report.open(encoding="utf-8") as rows:
        for row in rows:
            marker, separator, name = row.rstrip("\n").partition(" ")
            path = Path(name)
            if (
                not separator
                or marker not in {"=", "+", "-", "*"}
                or path.is_absolute()
                or path.as_posix() != name
                or ".." in path.parts
                or path in paths
            ):
                raise ValueError(
                    "The rclone source comparison contains an error or invalid row."
                )
            paths[path] = marker
    if not paths:
        raise ValueError("The rclone source comparison is empty.")
    return paths


def preflight(request: PaperIndexRequest, *, sync_report: Path) -> dict[str, str | int]:
    """Return the original writer action or verify that the run can skip indexing.

    The caller must supply the report from a successful dry run using the
    nightly writer's source, destination, checksum checks, and filter.
    """
    if request.run.max_files is not None or request.run.extensions is not None:
        raise ValueError("The nightly preflight requires the full default PDF scan.")
    paths = _read_sync_report(sync_report)
    if any(marker != "=" for marker in paths.values()):
        return {"action": "index", "reason": "source changes"}
    staged_pdfs = {
        path
        for path in paths
        if path.suffix.casefold() == ".pdf" and not is_ignored_discovery_path(path)
    }
    checkpoint = check_paper_index(request, synchronized_paths=staged_pdfs)
    if checkpoint["needs_indexing"]:
        return {"action": "index", "reason": "checkpoint changes"}
    if checkpoint["checkpoint_errors"]:
        raise ValueError("The checkpoint contains errors for files outside the current scan.")

    with closing(build_qdrant_client(qdrant_url=request.run.qdrant_url, timeout=10)) as client:
        collection = client.get_collection(request.run.collection)
    if collection.status != CollectionStatus.GREEN:
        raise ValueError("The reference Qdrant collection is not green.")
    for field in ("chunk_level", "doc_id"):
        index = collection.payload_schema.get(field)
        if index is None or index.data_type != PayloadSchemaType.KEYWORD:
            raise ValueError(
                f"The reference Qdrant collection lacks the {field} keyword index."
            )
    return {"action": "skip", "pdfs": checkpoint["pdfs"]}


def main(argv: Sequence[str] | None = None) -> int:
    """Print a checked nightly action as JSON."""
    parser = build_paper_index_parser()
    parser.description = "Check whether nightly reference ingestion needs the indexer."
    parser.add_argument(
        "--sync-report", type=Path, required=True, help="Successful rclone dry-run report"
    )
    parser.add_argument("--output", type=Path, help="Also write the action JSON to this file")
    args = parser.parse_args(argv)
    try:
        decision = preflight(build_paper_index_request(args), sync_report=args.sync_report)
        if args.output is not None:
            args.output.write_text(json.dumps(decision) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(decision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
