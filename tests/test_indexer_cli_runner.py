"""Regression tests for shared MCP indexer CLI dispatch helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

from ihv import index_code, index_images, index_papers, index_videos
from ihv.indexer_cli_parser import IndexerCommandParserSpec
from ihv.indexer_cli_runner import build_indexer_run_settings, run_indexer_cli_main


def test_indexer_run_settings_map_standard_parser_destinations(tmp_path: Path) -> None:
    """Map the common CLI namespace once, including extensions and positive limits."""
    args = argparse.Namespace(
        docs_dir=tmp_path / "docs",
        state_path=tmp_path / "state.json",
        qdrant_url="http://qdrant",
        collection="docs",
        embedding_model="bge",
        extensions=[".md", ".txt"],
        max_files=5,
        force_reindex=True,
        recreate_collection=True,
    )
    spec = IndexerCommandParserSpec(
        description="Index docs",
        path_flag="--docs-dir",
        path_help="Directory containing docs",
        path_required=True,
        collection_default="docs",
        embedding_model_default="bge",
        state_flag="--state-path",
        state_default=tmp_path / "default-state.json",
        state_help="Path to index state",
        extensions_default=(".md",),
        extensions_help="Document extensions",
    )
    settings = build_indexer_run_settings(args, spec)
    assert settings.root_dir == tmp_path / "docs"
    assert settings.state_path == tmp_path / "state.json"
    assert settings.qdrant_url == "http://qdrant"
    assert settings.collection == "docs"
    assert settings.embedding_model == "bge"
    assert settings.extensions == [".md", ".txt"]
    assert settings.max_files == 5
    assert settings.force_reindex is True
    assert settings.recreate_collection is True


def test_indexer_run_settings_support_custom_state_and_force_destinations(
    tmp_path: Path,
) -> None:
    """Preserve the paper CLI's custom destinations and indexer-owned extensions."""
    args = argparse.Namespace(
        papers_dir=tmp_path / "papers",
        state=tmp_path / "paper-state.json",
        qdrant_url="http://qdrant",
        collection="papers",
        embedding_model="bge",
        max_files=0,
        force=True,
        recreate_collection=False,
    )
    spec = IndexerCommandParserSpec(
        description="Index papers",
        path_flag="--papers-dir",
        path_help="Directory containing papers",
        path_default=tmp_path / "papers",
        collection_default="papers",
        embedding_model_default="bge",
        state_flag="--state",
        state_default=tmp_path / "paper-state.json",
        state_help="Path to paper index state",
        force_flag="--force",
        force_dest="force",
    )
    settings = build_indexer_run_settings(args, spec)
    assert settings.root_dir == tmp_path / "papers"
    assert settings.state_path == tmp_path / "paper-state.json"
    assert settings.extensions is None
    assert settings.max_files is None
    assert settings.force_reindex is True
    assert settings.recreate_collection is False


def test_indexer_cli_main_dispatches_and_prints_summary(capsys) -> None:
    """Run the complete lazy CLI flow with an explicit summary policy."""
    parser = argparse.ArgumentParser(description="Index docs")
    parser.add_argument("--value", default="demo")
    seen: list[str] = []

    def run_indexer(args) -> dict[str, object]:
        seen.append(args.value)
        return {
            "processed": 2,
            "skipped": 1,
            "failed": 0,
            "collection": "docs",
            "state_path": "state.json",
        }

    exit_code = run_indexer_cli_main(
        parser_factory=lambda: parser,
        run_indexer=run_indexer,
        summary_style="multiline",
        summary_label="Done",
        argv=["--value", "custom"],
    )
    assert exit_code == 0
    assert seen == ["custom"]
    assert capsys.readouterr().out == (
        "\n"
        "Done:\n"
        "  Processed: 2\n"
        "  Skipped: 1\n"
        "  Failed: 0\n"
        "  State: state.json\n"
        "  Collection: docs\n"
    )


def test_indexer_cli_main_uses_standard_completion_defaults(capsys) -> None:
    """Use the shared multiline completion label when an indexer has no special summary."""
    parser = argparse.ArgumentParser(description="Index docs")

    def run_indexer(_args) -> dict[str, object]:
        return {
            "processed": 1,
            "skipped": 0,
            "failed": 0,
            "collection": "docs",
            "state_path": "state.json",
        }

    assert (
        run_indexer_cli_main(parser_factory=lambda: parser, run_indexer=run_indexer, argv=[])
        == 0
    )
    assert capsys.readouterr().out == (
        "\n"
        "Indexing complete:\n"
        "  Processed: 1\n"
        "  Skipped: 0\n"
        "  Failed: 0\n"
        "  State: state.json\n"
        "  Collection: docs\n"
    )


def test_indexer_cli_main_builds_a_fresh_parser_per_call(capsys) -> None:
    """Keep reusable command bindings lazy without changing shared summary dispatch."""
    built_parsers: list[argparse.ArgumentParser] = []

    def parser_factory() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Index docs")
        parser.add_argument("--value", default="demo")
        built_parsers.append(parser)
        return parser

    def run_indexer(args) -> dict[str, object]:
        return {
            "processed": 1,
            "skipped": 0,
            "failed": 0,
            "collection": args.value,
            "state_path": "state.json",
        }

    for value in ("first", "second"):
        assert (
            run_indexer_cli_main(
                ["--value", value],
                parser_factory=parser_factory,
                run_indexer=run_indexer,
            )
            == 0
        )
        assert f"  Collection: {value}\n" in capsys.readouterr().out
    assert len(built_parsers) == 2
    assert built_parsers[0] is not built_parsers[1]


def test_indexer_entrypoints_bind_shared_main_dispatch(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    """Preserve each local parser and summary policy through the shared main adapter."""
    cases = (
        (index_code, "--repo-root", "repo_root", "Indexing complete"),
        (index_images, "--images-dir", "images_dir", "Indexing complete"),
        (index_papers, "--papers-dir", "papers_dir", "Indexed PDFs"),
        (index_videos, "--videos-dir", "videos_dir", "Indexing complete"),
    )
    for module, path_flag, path_dest, summary_label in cases:
        seen_paths: list[Path] = []

        def run_indexer(args) -> dict[str, object]:
            seen_paths.append(getattr(args, path_dest))
            return {
                "processed": 1,
                "skipped": 0,
                "failed": 0,
                "collection": "artifacts",
                "state_path": "state.json",
            }

        monkeypatch.setitem(module.main.keywords, "run_indexer", run_indexer)
        assert module.main([path_flag, str(tmp_path)]) == 0
        assert seen_paths == [tmp_path]
        assert summary_label in capsys.readouterr().out


def test_standard_indexers_use_shared_summary_defaults() -> None:
    """Keep standard commands free of copied summary settings while PDFs retain theirs."""
    for source_path in (
        "src/ihv/index_code.py",
        "src/ihv/index_images.py",
        "src/ihv/index_videos.py",
    ):
        source = Path(source_path).read_text(encoding="utf-8")
        assert "run_indexer_cli_main as _run_indexer_cli_main" in source
        assert "def main(" not in source
        assert "summary_style=" not in source
        assert "summary_label=" not in source
    paper_source = Path("src/ihv/index_papers.py").read_text(encoding="utf-8")
    assert "run_indexer_cli_main as _run_indexer_cli_main" in paper_source
    assert "def main(" not in paper_source
    assert 'summary_style="single-line"' in paper_source
    assert 'summary_label="Indexed PDFs"' in paper_source
    assert "include_failed=False" not in paper_source
