"""Integrazione con i moduli esistenti, senza mutare corpus, manifest o indice v3."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd

from movie_rag.recommendation_benchmark import (
    BenchmarkConfig,
    Protocol,
    descriptive_resources,
    digest,
)
from movie_rag.recommendation_experiments import load_vectors
from movie_rag.resource_adapters import (
    MovieLensV2Adapter,
    movie_filters_to_resource_filters,
)
from movie_rag.resource_embeddings import DenseEncoderSpec
from movie_rag.resource_mcp import create_resource_mcp_server
from movie_rag.resource_mcp_gateway import MCPResourceToolGateway
from movie_rag.resource_qdrant import (
    QdrantCollectionConfig,
    QdrantResourceRetriever,
    ensure_collection,
    upsert_resources,
)
from movie_rag.resource_service import RetrievalService, SearchProfile

from .agents import build_provider, load_config
from .controller import Controller
from .frozen_gte import build_frozen_gte_encoder


class Providers:
    """Costruzione lazy. Un modello configurato per D non serve nei flussi deterministici."""

    def __init__(self, config):
        self.config = config
        self.cache = {}

    def prepare(self, flow):
        for role in self.config.roles:
            if role != "orchestrator" or flow == "D":
                self[role]

    def __getitem__(self, role):
        profile = self.config.roles[role].profile
        if profile.profile_id not in self.cache:
            self.cache[profile.profile_id] = build_provider(profile)
        return self.cache[profile.profile_id]

    async def close(self):
        for provider in self.cache.values():
            if provider.profile.provider == "gemini":
                await provider._client.aio.aclose()
                provider._client.close()
            else:
                await provider._client.close()


def catalog_resources(frame):
    """Stessi testi TMDb di v3, più i soli metadati pubblici necessari ai filtri."""
    docs = descriptive_resources(frame)
    enriched = frame.copy()
    enriched["tmdb_title"] = [d.title for d in docs]
    adapter = MovieLensV2Adapter()
    enriched[adapter.text_column] = [d.text for d in docs]
    payloads = adapter.to_resources(enriched)
    output = []
    for d, p in zip(docs, payloads, strict=True):
        if str(d.resource_id) != str(p.resource_id):
            raise ValueError("ID del catalogo disallineati")
        metadata = dict(p.metadata, movie_id=int(d.resource_id))
        for field in ("runtime", "year"):
            if field in metadata:
                value = pd.to_numeric(metadata[field], errors="coerce")
                if pd.isna(value) or value <= 0:
                    metadata.pop(field)
                else:
                    metadata[field] = int(value)
        if "adult" in metadata and type(metadata["adult"]) in (int, float):
            if metadata["adult"] in (0, 1):
                metadata["adult"] = bool(metadata["adult"])
            else:
                metadata.pop("adult")
        if "adult" in metadata and isinstance(metadata["adult"], str):
            value = metadata["adult"].strip().lower()
            if value in ("true", "false", "0", "1"):
                metadata["adult"] = value in ("true", "1")
            else:
                metadata.pop("adult")
        output.append(d.model_copy(update={"metadata": metadata}))
    return output


def experiment_filters(filters):
    """Il controller, mai gli agenti, può imporre le esclusioni del benchmark."""
    params = dict(filters or {})
    blocked = params.pop("_exclude_profile", [])
    native = movie_filters_to_resource_filters(params)
    if blocked:
        native.none_of["movie_id"] = [int(i) for i in blocked]
    return native


def from_v3(root=".", *, embedding_revision=None):
    if embedding_revision is None:
        embedding_revision = load_config(Path(root) / "configs/orchestration_v2.json").settings.embedding_revision
    try:
        protocol = Protocol.load(BenchmarkConfig.load(root))
        vectors, embedding_id = load_vectors(protocol)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Manca un artefatto v3: {exc}") from exc
    config = protocol.config
    frame = pd.read_csv(config.root / config.values["catalog_path"])
    frame = frame[frame.movieId.isin(protocol.ids)].sort_values("movieId")
    docs = catalog_resources(frame)
    if [d.resource_id for d in docs] != protocol.ids.tolist():
        raise ValueError("Catalogo e vettori disallineati")
    embedding = config.values["embedding"]
    encoder = build_frozen_gte_encoder(
        DenseEncoderSpec(
            name="coldstart_no_interactions",
            model_name=embedding["model_name"],
            dimension=embedding["dimension"],
            trust_remote_code=True,
        ),
        embedding_revision,
    )
    return (
        docs,
        vectors,
        encoder,
        protocol,
        {
            "embedding_id": embedding_id,
            "manifest": digest(protocol.manifest),
            "embedding_revision": embedding_revision,
            "embedding_source": "local_snapshot",
        },
    )


@asynccontextmanager
async def search_gateway(docs, vectors, encoder, limit):
    """Qdrant locale e server MCP reali. Nessun accesso in scrittura a collezioni esistenti."""
    from mcp import Client
    from qdrant_client import QdrantClient

    db = QdrantClient(":memory:")
    try:
        index = QdrantCollectionConfig("movie_orchestration_v2", encoder.spec.dimension)
        ensure_collection(db, index)
        upsert_resources(db, index, docs, vectors, encoder.spec.model_name)
        service = RetrievalService(
            QdrantResourceRetriever(db, encoder, index),
            profiles={"ae": SearchProfile("ae", limit, limit)},
        )
        server = create_resource_mcp_server(
            service, filter_adapter=experiment_filters, default_profile_id="ae", exact=True
        )
        async with Client(server, raise_exceptions=True) as client:
            yield MCPResourceToolGateway(client)
    finally:
        db.close()


@asynccontextmanager
async def session(
    *, live=False, root=".", config_path="configs/orchestration_v2.json", directory=None
):
    """Usare una sola sessione per una serie di run, per riusare indice, encoder e provider."""
    root = Path(root)
    config = load_config(root / config_path)
    if not live:
        from .demo import demo_controller

        yield demo_controller(config, directory or root / "outputs/ae_demo")
        return
    from dotenv import load_dotenv

    load_dotenv(root / ".env", override=False)
    directory = directory or root / "outputs/ae_live"
    docs, vectors, encoder, protocol, identity = from_v3(
        root, embedding_revision=config.settings.embedding_revision
    )
    limit = max(config.settings.retrieval_k, config.settings.k0_k)
    backend = {
        "mode": "live",
        "corpus": digest([d.model_dump() for d in docs]),
        **identity,
        "index": "qdrant_memory_cosine_exact",
        "size": len(docs),
        "model_name": encoder.spec.model_name,
        "profile": "ae",
        "window": limit,
    }
    providers = Providers(config)
    try:
        # Prima di qualunque chiamata LLM, anche in caso di snapshot incompleto.
        encoder.load()
        async with search_gateway(docs, vectors, encoder, limit) as gateway:
            profiles = {
                sid: set(map(str, obs.movieId))
                for (sid, k), obs in protocol.observed.items()
                if k == 10
            }
            splits = {str(r.scenario_id): r.split for r in protocol.scenarios.itertuples()}

            def verify_inputs(case):
                if case.study in ("1A", "1B"):
                    if profiles.get(case.intent_id) != set(map(str, case.source_ids)):
                        raise ValueError(
                            f"{case.intent_id}: gli ID sorgente non coincidono con il profilo v3"
                        )
                    expected = "test" if case.split == "test" else "validation"
                    if splits[case.intent_id] != expected:
                        raise ValueError(f"{case.intent_id}: split non coerente con v3")

            yield Controller(
                config,
                providers,
                gateway,
                directory=directory,
                backend=backend,
                verify_inputs=verify_inputs,
            )
    finally:
        await providers.close()
        encoder.unload()
