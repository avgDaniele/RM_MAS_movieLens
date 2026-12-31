import csv
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from movie_orchestration import load_config
from movie_orchestration.controller import Controller
from movie_orchestration.demo import DemoProvider, demo_controller
from movie_orchestration.experiments import ablation_plan, campaign, k0_job, read_cards
from movie_orchestration.metrics import (
    k0_ratings,
    paired_de,
    rank_metrics,
    rates,
    view_metrics,
)
from movie_orchestration.pooling import (
    agreement_card,
    blind_pool,
    export_card,
    k0_pool,
    read_card,
    score_card,
    score_k0,
    structured,
    write_csv,
)
from movie_orchestration.runtime import catalog_resources, search_gateway


@pytest.fixture
def card():
    return read_cards("configs/orchestration_example.json")[0]


def test_scope_and_or(card):
    labels = {
        "1": {"R1": 2, "R2": 0, "R3": 1, "R4": 2},
        "2": {"R1": 0, "R2": 2, "R3": 0, "R4": 2},
        "3": {"R1": 0, "R2": 0, "R3": 2, "R4": 0},
    }
    m = view_metrics(["1"], card.requirements, labels)
    assert m["item_cvr"] == 0 and m["list_cvr"] == 0.5 and m["semantic"] == 0.5
    assert m["coverage"] == 0.625
    m = view_metrics(["1", "2", "3"], card.requirements, labels)
    assert m["coverage"] == 1 and m["item_cvr"] == pytest.approx(2 / 3)
    assert m["item_pairs"] == 9 and m["item_requirement_violation_rate"] == pytest.approx(3 / 9)
    assert m["list_cvr"] == 0
    m = view_metrics(["1"], card.requirements[1:3], labels)
    assert m["item_cvr"] == 1 and m["list_cvr"] == 1


def test_empty_and_unknown(card):
    m = view_metrics([], card.requirements, {})
    assert m["coverage"] == 0 and m["list_cvr"] == 1
    assert m["semantic"] is None and m["item_cvr"] is None
    assert view_metrics([], [], {})["list_cvr"] is None
    assert rank_metrics([], {}, 5)["ndcg@5"] is None
    assert rank_metrics([], {"1": 1}, 5)["ndcg@5"] == 0
    assert rank_metrics([], {"1": 1}, 5)["precision@5"] == 0
    assert rank_metrics(["1"], {"1": 1, "2": 2}, 5)["precision@5"] == 0.2
    m = view_metrics(["1"], card.requirements, {"1": {"R1": None, "R2": 0, "R3": 2, "R4": None}})
    assert m["coverage"] is None and m["item_unknown_pairs"] == 2
    assert m["list_cvr"] is None and m["item_cvr"] == 0
    assert rank_metrics(["1"], {"1": 2, "2": None}, 5)["ndcg@5"] is None
    assert structured(card.requirements[0], {}) is None
    assert structured(card.requirements[-1], {"year": 2000}) == 0
    assert structured(card.requirements[-1], {"year": 2001}) == 2


def fill(path):
    with path.open(encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))
    for record in records:
        for key in list(record):
            if key.startswith("R3 |") or key in ("R.G", "relevance"):
                record[key] = "2"
            if key == "interest":
                record[key] = "1"
            if key == "sufficient_info":
                record[key] = "YES"
            if key == "seen":
                record[key] = "NO"
    path.unlink()
    write_csv(path, records)


@pytest.mark.asyncio
async def test_blind_round_trip(tmp_path, card):
    app = demo_controller(load_config(), tmp_path / "runs")

    async def operator(job, run):
        return "Francia", ["R1"]

    runs = [r async for r in campaign(app, ablation_plan([card]), cards=[card], operator=operator)]
    pool = blind_pool(card, runs)
    assert len(pool) == 10
    assert all(not {"flow", "rank", "explanation", "validation"} & set(row) for row in pool)
    p = tmp_path / "labels.csv"
    export_card(p, card, runs)
    with pytest.raises(ValueError):
        read_card(p, card, runs)
    fill(p)
    frame = pd.DataFrame(score_card(p, card, runs))
    assert len(frame) == 10 and frame.mean_global.mean() == 1
    assert (frame["ndcg@5"] == 1).all()
    assert len(rates(frame)) == 10
    assert len(paired_de(frame, "full_coverage")) == 2
    partial = frame[frame.variant == "partial"].set_index("flow")
    assert partial.loc["B", "information_acquisition"] == 0.5
    assert partial.loc["A", "information_acquisition"] == 0


@pytest.mark.asyncio
async def test_k0_truth_and_baselines(tmp_path):
    app = demo_controller(load_config(), tmp_path)
    job = k0_job("u1", "test", source_ids=range(1, 11))
    r = await app.start(job.text, case=job.case)

    def frame(ids):
        return pd.DataFrame([{"scenario_id": "u1", "movieId": i, "rating": 5.0} for i in ids])

    truth = {
        "private_profile": frame(range(1, 11)),
        "fixed": frame(range(11, 31)),
        "extra": frame([31, 32]),
    }
    m = k0_ratings(r, **truth, baselines={"most_popular": [11], "gte_direct": []})
    assert len(m) == 8 and set(m.k) == {0} and set(m.n_relevant) == {20, 22}
    assert set(m[m.model == "gte_direct"]["ndcg@10"]) == {0}
    assert set(m[m.model == "llm_pipeline_final"]["n_hits_topk"]) == {10}
    with pytest.raises(ValueError):
        k0_ratings(r, **truth, baselines={"gte_direct": [1]})
    with pytest.raises(ValueError):
        k0_ratings(r, **{**truth, "extra": frame([2])})


@pytest.mark.asyncio
async def test_k0_human_pool(tmp_path):
    app = demo_controller(load_config(), tmp_path)
    job = k0_job("human1", "test", study="1C", participant_id="subject_1")
    run = await app.start(job.text, case=job.case)
    catalog = {mid: c.hit for mid, c in run.state.candidates.items()}
    baselines = {"most_popular": [1, 2], "gte_direct": [3, 4]}
    rows, _ = k0_pool(run, baselines, catalog)
    assert len(rows) == 10
    p = tmp_path / "labels.csv"
    write_csv(p, rows)
    fill(p)
    scores = score_k0(p, run, baselines, catalog)
    assert all(
        r["sufficient_info_yes"] == r["n_returned"] and r["seen_no"] == r["n_returned"]
        for r in scores
    )
    assert len(scores) == 8 and {r["dimension"] for r in scores} == {"relevance", "interest"}


@pytest.mark.asyncio
async def test_true_mcp_inmemory_qdrant(tmp_path):
    pytest.importorskip("mcp")
    pytest.importorskip("qdrant_client")

    class Encoder:
        spec = SimpleNamespace(name="fixture", model_name="fixture", dimension=2)

        def encode_query(self, s):
            return np.array([1.0, 0.0])

    frame = pd.DataFrame(
        [
            {
                "movieId": i,
                "tmdb_title": f"F{i}",
                "overview": "Memory",
                "tmdb_genres": "Drama",
                "release_year": 1990 + i,
                "tmdb_runtime": 90,
                "ml_tags": "SENTINEL",
                "production_countries": "IT" if i % 2 else "FR",
            }
            for i in range(1, 21)
        ]
    )
    docs = catalog_resources(frame)
    assert all("SENTINEL" not in d.text for d in docs)
    vectors = np.array([[1.0, i / 100] for i in range(1, 21)])
    async with search_gateway(docs, vectors, Encoder(), 10) as gateway:
        result, _ = await gateway.search_resources(
            query="q", filters={"countries": ["IT"], "min_year": 2001}
        )
        assert {h.resource_id for h in result.results} == {11, 13, 15, 17, 19}
        result, _ = await gateway.search_resources(query="q", filters={"min_year": 2030})
        assert result.status == "no_results"
        cfg = load_config()
        app = Controller(
            cfg,
            {role: DemoProvider() for role in cfg.roles},
            gateway,
            directory=tmp_path,
            backend={"mode": "integration"},
        )
        job = k0_job("u1", "test", source_ids=range(1, 11))
        run = await app.start(job.text, case=job.case)
        assert not run.error
        assert list(map(int, run.rankings["llm_pipeline_retrieval"])) == list(range(11, 21))
        assert len(run.rankings["llm_pipeline_final"]) == 10
        assert "_exclude_profile" not in str(run.calls[-1].arguments)


@pytest.mark.asyncio
async def test_agreement_on_preselected_subset(tmp_path, card):
    app = demo_controller(load_config(), tmp_path / "runs")
    job = ablation_plan([card])[0]
    run = await app.start(job.text, case=job.case)
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    export_card(first, card, [run])
    fill(first)
    with first.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))[:3]
    rows[0]["R.G"] = "0"
    rows[1]["R.G"] = "1"
    rows[0]["R3 | Memoria o identità"] = "UNKNOWN"
    write_csv(second, rows)
    semantic, global_ = agreement_card(first, second, card, [run])
    assert semantic["n_pairs"] == 2 and semantic["n_unknown"] == 1
    assert semantic["exact_agreement"] == 1
    assert global_["gap_0"] == global_["gap_1"] == global_["gap_2"] == 1
    assert global_["mean_absolute_gap"] == 1
    with pytest.raises(ValueError):
        score_card(second, card, [run])


@pytest.mark.asyncio
async def test_k0_pool_with_all_empty_lists(tmp_path):
    app = demo_controller(load_config(), tmp_path)
    job = k0_job("spontaneous", "test", study="1C", participant_id="p")
    run = await app.start(job.text, case=job.case)
    run.rankings = {model: [] for model in run.rankings}
    baseline = {"most_popular": [], "gte_direct": []}
    rows, _ = k0_pool(run, baseline, {})
    path = tmp_path / "empty.csv"
    write_csv(path, rows)
    metrics = score_k0(path, run, baseline, {})
    assert len(metrics) == 8 and all(
        m["precision@10"] == 0 and m["ndcg@10"] is None for m in metrics
    )
