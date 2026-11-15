"""Regression tests for shared MCP indexer CLI parser helpers."""

from __future__ import annotations

from pathlib import Path

from ihv.indexer_cli_parser import IndexerCommandParserSpec


def test_indexer_command_parser_spec_builds_common_parser(tmp_path: Path) -> None:
    """Build the shared indexer parser from one typed spec object."""
    state_path = tmp_path / "state.json"
    docs_dir = tmp_path / "docs"
    parser = IndexerCommandParserSpec(
        description="Index docs",
        path_flag="--docs-dir",
        path_help="Directory containing docs",
        path_required=True,
        collection_default="docs",
        embedding_model_default="bge",
        state_flag="--state-path",
        state_default=state_path,
        state_help="Path to index state",
        extensions_default=(".md", ".txt"),
        extensions_help="Doc extensions",
    ).build_parser()
    args = parser.parse_args(
        [
            "--docs-dir",
            str(docs_dir),
            "--qdrant-url",
            "http://qdrant",
            "--collection",
            "custom",
            "--embedding-model",
            "custom-model",
            "--state-path",
            str(state_path),
            "--extensions",
            ".md",
            "--max-files",
            "5",
            "--force-reindex",
            "--recreate-collection",
        ]
    )
    assert args.docs_dir == docs_dir
    assert args.qdrant_url == "http://qdrant"
    assert args.collection == "custom"
    assert args.embedding_model == "custom-model"
    assert args.state_path == state_path
    assert args.extensions == [".md"]
    assert args.max_files == 5
    assert args.force_reindex is True
    assert args.recreate_collection is True


def test_indexer_command_parser_spec_keeps_custom_force_destination() -> None:
    """Preserve the paper indexer's `--force` destination while using the spec object."""
    parser = IndexerCommandParserSpec(
        description="Index papers",
        path_flag="--papers-dir",
        path_help="Directory containing PDFs",
        path_default=Path("papers"),
        collection_default="ihv_chunks",
        embedding_model_default="bge",
        state_flag="--state",
        state_default=Path("data/index_state.json"),
        state_help="Path to index state",
        force_flag="--force",
        force_dest="force",
    ).build_parser()
    args = parser.parse_args(["--force"])
    assert args.papers_dir == Path("papers")
    assert args.force is True
    assert not hasattr(args, "force_reindex")
