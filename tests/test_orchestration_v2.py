"""Percorsi, budget, isolamento, contratti, retry e checkpoint, senza rete."""

import json
from types import SimpleNamespace

import pytest

from movie_orchestration import Case, load_config, load_run
from movie_orchestration.contracts import Decision, Filters
from movie_orchestration.controller import describe
from movie_orchestration.demo import DemoGateway, DemoProvider, demo_controller, query
from movie_orchestration.experiments import ablation_plan, campaign, k0_job, read_cards
from movie_orchestration.metrics import process

pytestmark = pytest.mark.asyncio


@pytest.fixture
def app(tmp_path):
    cfg = load_config()
    cfg.settings.retry_delay_seconds = 0.0
    return demo_controller(cfg, tmp_path)


class Script:
    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = []

    async def generate_text(self, **kwargs):
        self.calls.append(kwargs)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if step is None:
            return await DemoProvider().generate_text(**kwargs)
        return SimpleNamespace(
            text=step if isinstance(step, str) else json.dumps(step),
            trace={"usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}},
        )


def assessment(status="PARTIAL", question=None, retrieval=None):
    return {
        "validation_status": status,
        "assessment": "Diagnosi",
        "proposed_clarification": question,
        "proposed_retrieval": query(retrieval) if retrieval else None,
    }


def elic(ask=None):
    return {
        "intent": {
            "overall": "La richiesta intera",
            "semantic_query": "concept",
            "constraints": ["un requisito"],
        },
        "query": query("memory"),
        "rationale": "Elicito",
        "proposed_clarification": ask,
    }


def answer(ids, status="SUCCESS"):
    return {
        "final_status": status,
        "rationale": "Proposta",
        "limitations": [],
        "answer": "Risposta",
        "recommendations": [{"resource_id": mid, "explanation": "Motivo"} for mid in ids],
    }


@pytest.mark.parametrize(
    "flow,actions,remaining",
    [
        ("A", ["RETRIEVE", "FINISH"], (0, 0)),
        ("B", ["RETRIEVE", "CLARIFY", "RETRIEVE", "FINISH"], (1, 1)),
        ("C", ["RETRIEVE", "RETRIEVE", "FINISH"], (0, 1)),
        ("D", ["RETRIEVE", "RETRIEVE", "FINISH"], (2, 1)),
        ("E", ["RETRIEVE", "CLARIFY", "RETRIEVE", "FINISH"], (1, 1)),
    ],
)
async def test_paths(app, flow, actions, remaining):
    run = await app.start("Vorrei un film", flow)
    if run.question:
        assert flow in "BE" and run.state.workflow_status == "WAITING_USER"
        # Ripresa da una nuova istanza.
        app = demo_controller(app.config, app.directory)
        run = await app.reply(run.run_id, "Mi interessa il tema della memoria")
    s = run.state
    assert (s.budget.budget_clarify, s.budget.budget_retrieve) == remaining
    assert [d.action for d in s.decisions] == actions
    assert s.workflow_status == "COMPLETED" and not run.error
    assert len(s.final_answer.recommendations) == 5
    assert len(s.validations) == len(s.searches)
    assert process(run)["orchestrator_calls"] == (2 if flow == "D" else 0)
    if flow != "A":
        assert s.candidates["6"].search_numbers == [1, 2]
        assert s.searches[1].new_ids == ["11", "12", "13", "14", "15"]
    assert run == load_run(app.directory, run.run_id)
    with pytest.raises(ValueError):
        await app.reply(run.run_id, "Sovrascrivi")
    with pytest.raises(FileExistsError):
        await app.start("bis", flow, run_id=run.run_id)


async def test_budget_global_no_extra_wait(app):
    app.providers["elicitation"] = Script(elic("Quale tema?"), elic(), elic())
    app.providers["validator"] = Script(
        assessment(question="Quale durata?", retrieval="second"),
        assessment(question="Altri dettagli?", retrieval="third"),
        assessment(question="Ancora?", retrieval="fourth"),
    )
    r = await app.start("Prova", "E")
    assert r.question == "Quale tema?" and not r.state.searches
    r = await app.reply(r.run_id, "memoria")
    assert r.question == "Quale durata?"
    r = await app.reply(r.run_id, "90 minuti")
    assert r.state.termination_reason == "BUDGET_EXHAUSTED"
    assert len(r.state.searches) == 3
    assert process(r)["clarifications"] == 2
    assert r.state.budget.allowed() == ["FINISH"]


async def test_b_never_autonomous_and_c_never_asks(app):
    app.providers["validator"] = Script(assessment(retrieval="more"))
    b = await app.start("query", "B")
    assert b.state.termination_reason == "NO_CORRECTIVE_ACTION"
    app.providers["elicitation"] = Script(elic("Mi dici?"))
    app.providers["validator"] = Script(assessment(question="Risposta?"))
    c = await app.start("query", "C")
    assert len(b.state.searches) == len(c.state.searches) == 1 and not c.question


async def test_sufficient_on_last_retrieval(app):
    app.providers["validator"] = Script(
        assessment(retrieval="second"),
        assessment(retrieval="third"),
        assessment("SUFFICIENT", question="Ancora?", retrieval="fourth"),
    )
    r = await app.start("xxx", "E")
    assert r.state.termination_reason == "OBJECTIVE_REACHED" and r.state.budget.budget_retrieve == 0


async def test_no_retrieval_no_clarify(app):
    app.providers["validator"] = Script(
        assessment(retrieval="second"),
        assessment(retrieval="third"),
        assessment(question="Ancora?"),
    )
    r = await app.start("xxx", "E")
    assert not r.question and r.state.termination_reason == "BUDGET_EXHAUSTED"


async def test_validator_duplicates_blocked(app):
    app.providers["validator"] = Script(
        assessment(question="Q?"), assessment(question=" q? ", retrieval="MEMORY")
    )
    r = await app.start("xxx", "E")
    r = await app.reply(r.run_id, "ok")
    assert r.state.termination_reason == "NO_CORRECTIVE_ACTION"


async def test_d_is_free_to_modify_filters_and_ignore_diagnosis(app):
    app.providers["validator"] = Script(assessment("SUFFICIENT"), assessment())
    app.providers["orchestrator"] = Script(
        {
            "action": "RETRIEVE",
            "query": {"semantic_query": "different", "filters": {"max_year": 2000}},
            "rationale": "altro ramo",
        },
        {"action": "FINISH", "reason": "STRATEGIC_FINISH", "rationale": "basta"},
    )
    r = await app.start("input", "D")
    assert r.state.last_query.filters.max_year == 2000
    assert r.state.intent.semantic_query == "memory"
    assert r.state.termination_reason == "STRATEGIC_FINISH"
    assert r.state.final_status == "SUCCESS"


async def test_forbidden_action_d(app):
    app.providers["orchestrator"] = Script(
        *[{"action": "RETRIEVE", "query": query(str(i)), "rationale": "ancora"} for i in range(3)]
    )
    r = await app.start("input", "D")
    assert "vietata" in r.error and r.state.final_status == "ERROR"
    assert len(r.state.searches) == 3 and process(r)["retries"] == 0


@pytest.mark.parametrize(
    "role,value",
    [
        ("elicitation", "not-json"),
        ("elicitation", {**elic(), "query": {"semantic_query": "ok", "filters": {"invalid": 4}}}),
        ("validator", {**assessment(), "referenced_ids": [4000]}),
        ("validator", {**assessment(), "validation_status": "ERROR"}),
        ("orchestrator", {"action": "CLARIFY", "query": query("test"), "rationale": "why"}),
        ("answer", answer(["1", 1])),
        ("answer", answer([1, 2, 3, 4, 5, 6])),
        ("answer", answer([1, 999])),
        ("answer", answer([])),
    ],
)
async def test_contract_violations_are_not_retried(app, role, value):
    agent = Script(value)
    app.providers[role] = agent
    r = await app.start("x", "D")
    assert len(agent.calls) == 1
    assert r.state.final_status == "ERROR" and r.state.termination_reason == "TECHNICAL_ERROR"
    assert r.state.workflow_status == "FAILED" and r.calls[-1].raw
    assert r.state.final_answer is None and "llm_pipeline_final" not in r.rankings
    assert process(r)["empty"] is None
    assert r.calls[-1].error and r == load_run(app.directory, r.run_id)


async def test_retry_success(app):
    fake = Script(TimeoutError(), elic())
    app.providers["elicitation"] = fake
    run = await app.start("x")
    assert fake.calls[0] == fake.calls[1]
    assert process(run)["llm_calls"] == 4 and process(run)["retries"] == 1
    assert process(run)["total_tokens_known"] == 7 and process(run)["total_tokens"] is None
    assert run.state.final_status == "SUCCESS"


async def test_retry_persistent(app):
    app.providers["elicitation"] = Script(ConnectionError(), TimeoutError())
    run = await app.start("x")
    assert len(run.calls) == 2 and run.state.final_status == "ERROR"


async def test_describe_includes_redacted_provider_message():
    class OpenAIError(Exception):
        status_code = 400
        body = {
            "error": {
                "message": (
                    "Unsupported model sk-proj-abcdefghijk; Authorization: Bearer secret-value; "
                    "https://api.example.test/v1?api_key=url-secret"
                )
            }
        }

    description = describe(OpenAIError())

    assert description.startswith("OpenAIError (code=400): Unsupported model [REDACTED]")
    assert "Authorization: [REDACTED]" in description
    assert "[URL]" in description
    assert "secret-value" not in description and "url-secret" not in description

    class GeminiError(Exception):
        message = "Model unavailable"

    assert "Model unavailable" in describe(GeminiError())


async def test_retry_mcp(app):
    class Gateway:
        def __init__(self):
            self.calls = []

        async def search_resources(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise TimeoutError()
            return await DemoGateway().search_resources(**kwargs)

    app.gateway = Gateway()
    r = await app.start("query")
    assert app.gateway.calls[0] == app.gateway.calls[1]
    assert process(r)["mcp_calls"] == 2 and process(r)["retrievals"] == 1 and not r.error


async def test_empty(app):
    class Gateway:
        async def search_resources(self, **kwargs):
            resp, trace = await DemoGateway().search_resources(**kwargs)
            return resp.model_copy(
                update={"status": "no_results", "results": [], "returned_count": 0}
            ), trace

    app.gateway = Gateway()
    app.providers["validator"] = Script(assessment("INSUFFICIENT"))
    r = await app.start("empty")
    assert r.state.final_status == "INSUFFICIENT" and not r.error
    assert r.rankings["llm_pipeline_final"] == [] and process(r)["empty"]


async def test_private_context(app):
    case = Case(
        intent_id="secret_id",
        variant="partial",
        initial_ids=["secret1"],
        requirement_ids=["secret1", "secret2", "secret3"],
    )
    r = await app.start("generic", "E", case=case)
    with pytest.raises(ValueError):
        await app.reply(r.run_id, "x", disclosed=["invalid"])
    r = await app.reply(r.run_id, "memory", disclosed=["secret2"])
    assert process(r)["information_acquisition"] == 0.5
    assert all("secret" not in json.dumps(x.arguments) for x in r.calls)


async def test_k0_excluded_before_top10(app):
    job = k0_job("scenario", "  Testo originale.  ", source_ids=range(1, 11))
    r = await app.start(job.text, case=job.case)
    assert not r.error and r.state.conversation[0].text == job.text
    assert list(map(int, r.rankings["llm_pipeline_retrieval"])) == list(range(11, 21))
    assert list(map(int, r.rankings["llm_pipeline_final"])) == list(range(20, 10, -1))
    assert r.calls[1].arguments["limit"] == 10
    assert all(
        "_exclude_profile" not in json.dumps(x.arguments) for x in r.calls if x.actor != "mcp"
    )
    with pytest.raises(ValueError):
        await app.start(job.text, flow="D", case=job.case)


async def test_k0_detect_leakage(app):
    class Bad:
        async def search_resources(self, query, filters, limit):
            return await DemoGateway().search_resources(query=query, filters={}, limit=limit)

    app.gateway = Bad()
    job = k0_job("xxx", "titolo", source_ids=range(1, 11))
    r = await app.start(job.text, case=job.case)
    assert r.state.final_status == "ERROR" and not r.state.candidates


async def test_plan_and_restart(app):
    cards = read_cards("configs/orchestration_example.json")
    jobs = ablation_plan(cards)
    first = [r async for r in campaign(app, jobs, cards=cards, max_new=2)]
    assert len(first) == 2 and first[1].question

    async def operator(job, run):
        return "tema", []

    second = [r async for r in campaign(app, jobs, cards=cards, operator=operator)]
    assert len(second) == 10 and all(r.state.workflow_status == "COMPLETED" for r in second)
    assert second[0] == first[0] and second[1].run_id == first[1].run_id
    with pytest.raises(FileExistsError):
        _ = [r async for r in campaign(app, jobs[::-1], cards=cards)]


async def test_incompatible_resume(app):
    r = await app.start("input", "B")
    cfg = app.config.model_copy(deep=True)
    cfg.settings.final_k = 4
    other = demo_controller(cfg, app.directory)
    with pytest.raises(ValueError):
        await other.reply(r.run_id, "abc")


async def test_schema_negative_cases():
    for item in (
        {"adult": "false"},
        {"max_year": "2010"},
        {"countries": ["Italia"]},
        {"min_runtime": 100, "max_runtime": 80},
        {"exclude_genres": ["  "]},
    ):
        with pytest.raises(ValueError):
            Filters.model_validate(item)
    with pytest.raises(ValueError):
        Decision(action="FINISH", rationale="fine")


async def test_plan_count():
    one = read_cards("configs/orchestration_example.json")[0]
    cards = [one.model_copy(update={"intent_id": str(i), "repeat_de": i < 4}) for i in range(12)]
    assert len(ablation_plan(cards[:4])) == 40
    assert len(ablation_plan(cards, "test")) == 152
