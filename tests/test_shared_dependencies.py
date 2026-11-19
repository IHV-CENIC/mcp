"""Keep MCP consumers on their declared shared IHV sources."""

from importlib.util import find_spec
from pathlib import Path
from common.config import environment
from common.values import numeric_values
from ihv import index_papers, indexer_artifact_arguments, indexer_cli_runner

ROOT = Path(__file__).resolve().parents[1]


def test_mcp_configuration_uses_repository_environment_parsers() -> None:
    """Retire the MCP-local parser module after migrating every direct consumer."""

    from ihv import embedding_config, mcp_server_config, qdrant_transport

    assert find_spec("ihv.env_helpers") is None
    assert embedding_config._parse_bool is environment.parse_bool
    assert embedding_config._parse_csv_ints is environment.parse_csv_ints
    assert embedding_config._parse_positive_int is environment.parse_positive_int
    assert mcp_server_config._parse_bool is environment.parse_bool
    assert mcp_server_config._parse_csv is environment.parse_csv
    assert mcp_server_config._parse_float is environment.parse_float
    assert mcp_server_config._parse_int is environment.parse_int
    assert qdrant_transport._parse_int is environment.parse_int


def test_mcp_numeric_consumers_use_shared_ihv_owner():
    """Keep retrieval numeric parsing on the declared IHV common dependency."""
    assert not hasattr(indexer_artifact_arguments, "positive_int_or_none")
    for consumer in (index_papers, indexer_cli_runner):
        assert consumer._positive_int_or_none is numeric_values.positive_int_or_none


def test_mcp_persisted_timestamps_use_shared_ihv_owner():
    """Keep persisted retrieval timestamps on the shared explicit-offset owner."""
    source = (ROOT / "src/ihv/indexing_state.py").read_text()
    assert "utc_now_iso_offset" in source
    assert "def _iso_utc_now(" not in source
    for expression in (
        "datetime.now(UTC).isoformat()",
        "datetime.now(UTC).replace(microsecond=0).isoformat()",
        "datetime.now(timezone.utc).isoformat()",
        "datetime.now(tz=timezone.utc).isoformat()",
        "dt.datetime.now(dt.timezone.utc).isoformat()",
    ):
        assert expression not in source
