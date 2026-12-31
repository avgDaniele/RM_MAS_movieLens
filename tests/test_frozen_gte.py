import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from movie_orchestration.agents import Settings, load_config
from movie_orchestration.frozen_gte import build_frozen_gte_encoder
from movie_rag.resource_embeddings import GTE_MULTILINGUAL_BASE as spec

REV = "9bbca17d9273fd0d03d5725c7a4b0f6b45142062"


@pytest.mark.parametrize("value", ["main", "abc", "../" + "0" * 37, "g" * 40])
def test_revision(value):
    cfg = load_config().settings
    assert cfg.embedding_revision == REV
    with pytest.raises(ValidationError):
        Settings.model_validate({**cfg.model_dump(), "embedding_revision": value})


def test_missing_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=REV):
        build_frozen_gte_encoder(spec, REV)


def test_load_local_only(tmp_path, monkeypatch):
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    path = tmp_path / "hub/models--Alibaba-NLP--gte-multilingual-base/snapshots" / REV
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    ctor = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=ctor))
    encoder = build_frozen_gte_encoder(spec, REV)
    assert encoder.model_name == spec.model_name
    ctor.return_value.get_sentence_embedding_dimension.return_value = 384
    with pytest.raises(RuntimeError, match="Dimensione"):
        encoder.load()
    ctor.reset_mock()
    ctor.return_value.get_sentence_embedding_dimension.return_value = 768
    assert encoder.load().load() is encoder
    ctor.assert_called_once_with(str(path), local_files_only=True, trust_remote_code=True, device=None)
