"""Regression coverage for direct embedding configuration and execution owners."""

from __future__ import annotations

from pathlib import Path

from ihv import embedding_config, embeddings


class FakeVector(list[float]):
    """Expose the vector conversion contract returned by FastEmbed."""

    def tolist(self) -> list[float]:
        """Return the vector as a plain list."""
        return list(self)


def test_embedding_runtime_config_parses_environment_and_builds_kwargs(
    monkeypatch,
) -> None:
    """Keep environment parsing and FastEmbed argument projection on the config owner."""
    monkeypatch.setenv("EMBEDDING_THREADS", "8")
    monkeypatch.setenv("EMBEDDING_CUDA", "true")
    monkeypatch.setenv("EMBEDDING_DEVICE_IDS", "0, 2, invalid")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "128")

    config = embedding_config.load_embedding_runtime_config(default_batch_size=32)

    assert config == embedding_config.EmbeddingRuntimeConfig(
        threads=8,
        cuda=True,
        device_ids=(0, 2),
        batch_size=128,
    )
    assert config.text_embedding_kwargs(model_name="demo-model") == {
        "model_name": "demo-model",
        "threads": 8,
        "cuda": True,
        "device_ids": [0, 2],
    }


def test_create_text_embedder_retries_invalid_cache_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Purge a corrupted optimized model before the single configured retry."""
    optimized_model = tmp_path / "nested" / "model_optimized.onnx"
    optimized_model.parent.mkdir()
    optimized_model.write_bytes(b"corrupt")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
    calls: list[dict[str, object]] = []
    expected_embedder = object()

    def fake_text_embedding(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("INVALID_PROTOBUF")
        return expected_embedder

    monkeypatch.setattr(embeddings, "TextEmbedding", fake_text_embedding)
    config = embedding_config.EmbeddingRuntimeConfig(
        threads=4,
        cuda=True,
        device_ids=(1,),
    )

    assert (
        embeddings.create_text_embedder(
            model_name="demo-model",
            runtime_config=config,
            retry_invalid_protobuf=True,
        )
        is expected_embedder
    )
    assert calls == [config.text_embedding_kwargs(model_name="demo-model")] * 2
    assert not optimized_model.exists()


def test_embed_texts_returns_plain_vectors(monkeypatch) -> None:
    """Keep one-shot vector conversion in the FastEmbed execution owner."""

    class FakeTextEmbedding:
        """Return deterministic vectors for one configured model."""

        def __init__(self, *, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str]) -> list[FakeVector]:
            assert self.model_name == "demo-model"
            assert texts == ["first", "second"]
            return [FakeVector([1.0, 0.0]), FakeVector([0.0, 1.0])]

    monkeypatch.setattr(embeddings, "TextEmbedding", FakeTextEmbedding)

    assert embeddings.embed_texts(["first", "second"], model_name="demo-model") == [
        [1.0, 0.0],
        [0.0, 1.0],
    ]


def test_embedding_owners_expose_exact_direct_contracts() -> None:
    """Keep configuration and cache internals off the execution surface."""
    assert embedding_config.__all__ == [
        "EmbeddingRuntimeConfig",
        "load_embedding_runtime_config",
    ]
    assert embeddings.__all__ == ["create_text_embedder", "embed_texts"]
    assert not hasattr(embeddings, "EmbeddingRuntimeConfig")
    assert not hasattr(embeddings, "load_embedding_runtime_config")
    assert not hasattr(embeddings, "purge_fastembed_optimized_model_cache")
