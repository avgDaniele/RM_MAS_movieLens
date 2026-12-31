"""Prove degli SDK installati tramite trasporto HTTP simulato e del caricamento v3."""

import json

import numpy as np
import pandas as pd
import pytest

from movie_orchestration.agents import _GeminiJSON, _OpenAIJSON
from movie_rag.llm_config import load_llm_config


def arguments():
    return {
        "agent": "answer",
        "prompt_version": "v2",
        "system_prompt": "Solo JSON",
        "user_prompt": "{}",
    }


@pytest.mark.asyncio
async def test_openai_responses_json():
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    profile = load_llm_config("configs/llm_profiles_v2.json").get_llm_profile("openai_default")
    calls = []

    def mock(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "resp_f",
                "object": "response",
                "model": "offline",
                "created_at": 1,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_x",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "{}", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
        client = openai.AsyncOpenAI(api_key="offline", max_retries=0, http_client=http)
        result = await _OpenAIJSON(profile, client=client).generate_text(**arguments())
    assert result.text == "{}" and result.trace.usage.total_tokens == 15
    assert len(calls) == 1 and "temperature" not in calls[0]
    assert "json" in calls[0]["input"].casefold()
    assert calls[0]["text"]["format"]["type"] == "json_object"


@pytest.mark.asyncio
async def test_gemini_json():
    httpx = pytest.importorskip("httpx")
    genai = pytest.importorskip("google.genai")
    profile = load_llm_config("configs/llm_profiles_v2.json").get_llm_profile("gemini_free")
    calls = []

    def mock(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "{}"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
        client = genai.Client(
            api_key="offline",
            http_options=genai.types.HttpOptions(
                httpx_async_client=http, retry_options=genai.types.HttpRetryOptions(attempts=1)
            ),
        )
        try:
            result = await _GeminiJSON(profile, client=client).generate_text(**arguments())
        finally:
            await client.aio.aclose()
            client.close()
    assert result.text == "{}" and result.trace.usage.total_tokens == 15
    assert (
        len(calls) == 1 and calls[0]["generationConfig"]["responseMimeType"] == "application/json"
    )


@pytest.mark.asyncio
async def test_pipeline_from_synthetic_v3(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    pytest.importorskip("qdrant_client")
    pytest.importorskip("dotenv")
    import shutil

    from movie_orchestration import runtime
    from movie_orchestration.demo import DemoProvider
    from movie_orchestration.experiments import k0_job
    from movie_rag.recommendation_benchmark import (
        BenchmarkConfig,
        Protocol,
        file_hash,
        source_hashes,
        write_json_once,
    )
    from movie_rag.recommendation_experiments import _embedding_identity, _resources

    shutil.copytree("configs", tmp_path / "configs")
    cfg = BenchmarkConfig.load(tmp_path)
    root = cfg.base
    ids = np.arange(1, 21)
    catalog = tmp_path / cfg.values["catalog_path"]
    movies = tmp_path / cfg.values["movies_path"]
    catalog.parent.mkdir(parents=True, exist_ok=True)
    movies.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "movieId": ids,
            "tmdb_title": [f"F{i}" for i in ids],
            "release_year": 1990 + ids,
            "overview": "Test",
            "tmdb_genres": "Drama",
        }
    ).to_csv(catalog, index=False)
    pd.DataFrame({"movieId": ids}).to_csv(movies, index=False)
    (root / "inputs").mkdir(parents=True)
    files = {}
    for name, rows in {
        "catalog_movie_ids": {"movieId": ids},
        "train_ratings": {"movieId": ids, "userId": 5, "rating": 4},
        "scenarios": {"scenario_id": ["x"], "userId": 1, "split": "validation", "rep": 0},
        "scenario_levels": {"scenario_id": ["x"], "k": 10},
        "visible_interactions": {"scenario_id": "x", "k": 10, "movieId": ids[:10], "rating": 4},
    }.items():
        name = "inputs/" + name + ".csv"
        pd.DataFrame(rows).to_csv(root / name, index=False)
        files[name] = file_hash(root / name)
    write_json_once(
        root / "protocol_manifest.json",
        {
            "files": files,
            "code": source_hashes(tmp_path),
            "config_hash": cfg.fingerprint,
            "catalog_hash": file_hash(catalog),
            "movies_hash": file_hash(movies),
        },
    )
    protocol = Protocol.load(cfg)
    cache = root / "artifacts/embeddings"
    cache.mkdir(parents=True)
    vectors = np.eye(20, 768, dtype=np.float32)
    np.savez_compressed(cache / "vectors.npz", movie_ids=ids, vectors=vectors)
    write_json_once(
        cache / "manifest.json",
        {
            "identity": _embedding_identity(protocol, _resources(protocol)),
            "vectors_hash": file_hash(cache / "vectors.npz"),
        },
    )
    monkeypatch.setattr(runtime, "build_provider", lambda profile: DemoProvider())

    async def close(self):
        pass

    monkeypatch.setattr(runtime.Providers, "close", close)
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    revision = "a" * 40
    custom = tmp_path / "configs/pilot.json"
    settings = json.loads((tmp_path / "configs/orchestration_v2.json").read_text())
    custom.write_text(json.dumps({**settings, "embedding_revision": revision}))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snapshot = tmp_path / "models--Alibaba-NLP--gte-multilingual-base" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    constructor = Mock()
    constructor.return_value.get_sentence_embedding_dimension.return_value = 768
    constructor.return_value.encode.return_value = vectors[10:11]
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    async with runtime.session(live=True, root=tmp_path, config_path=custom) as controller:
        constructor.assert_called_once_with(
            str(snapshot), local_files_only=True, trust_remote_code=True, device=None
        )
        assert controller.snapshot["backend"]["embedding_revision"] == revision
        assert controller.snapshot["backend"]["model_name"] == "Alibaba-NLP/gte-multilingual-base"
        job = k0_job("x", "Memory", source_ids=ids[:10])
        r = await controller.start(job.text, case=job.case)
        assert not r.error
        assert set(r.rankings["llm_pipeline_retrieval"]) == set(map(str, ids[10:]))
        with pytest.raises(ValueError, match="profilo"):
            await controller.start("x", case=k0_job("x", "x", source_ids=ids[1:11]).case)
        with pytest.raises(ValueError, match="split"):
            await controller.start(
                "x", case=k0_job("x", "x", source_ids=ids[:10], split="test").case
            )
