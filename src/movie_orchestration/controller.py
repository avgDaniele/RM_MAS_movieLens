"""Una macchina a stati per A–E e k=0. I/O asincrono, stato persistito per run."""

from __future__ import annotations

import asyncio
import re
from copy import deepcopy
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError

from movie_rag.recommendation_benchmark import digest
from movie_rag.resource_models import ResourceSearchResponse

from . import policy
from .agents import Configuration, context_for
from .contracts import (
    OUTPUTS,
    Call,
    Candidate,
    Case,
    Disclosure,
    Event,
    Flow,
    Run,
    Search,
    Step,
    Turn,
    WorkflowState,
    now,
)
from .storage import exclusive, load_run, path_for, save_run


def transient(exc):
    """Solo timeout, guasti di trasporto o stati HTTP transitori noti."""
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code in (408, 429, 500, 502, 503, 504):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return type(exc).__name__ in {
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "APIConnectionError",
        "APITimeoutError",
    }


def describe(exc):
    if isinstance(exc, ValidationError):
        return str(exc.errors(include_input=False, include_context=False, include_url=False))
    if type(exc) is ValueError:
        return str(exc)
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    message = _provider_message(exc)
    detail = f": {message}" if message else ""
    return f"{type(exc).__name__} (code={code}){detail}"


def _provider_message(exc):
    candidates = []
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            candidates.append(error.get("message"))
        elif isinstance(error, str):
            candidates.append(error)
        candidates.append(body.get("message"))
    candidates.append(getattr(exc, "message", None))
    message = next(
        (value.strip() for value in candidates if isinstance(value, str) and value.strip()),
        None,
    )
    if message is None:
        return None

    message = re.sub(
        r"""(?i)\b(authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret)(\s*[:=]\s*)(?:"[^"]*"|'[^']*'|(?:Bearer\s+)?[^\s,;}\]]+)""",
        r"\1\2[REDACTED]",
        message,
    )
    message = re.sub(r"(?i)\bBearer\s+[^\s,;}\]]+", "Bearer [REDACTED]", message)
    message = re.sub(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})\b",
        "[REDACTED]",
        message,
    )
    message = re.sub(r"https?://[^\s<>\]\)]+", "[URL]", message)
    message = re.sub(r"\s+", " ", message).strip()
    return message[:1000] + ("..." if len(message) > 1000 else "")


class Controller:
    """providers è una mappa per ruolo. gateway espone search_resources come MCPResourceToolGateway."""

    def __init__(
        self, config: Configuration, providers, gateway, *, directory, backend, verify_inputs=None
    ):
        self.config = config.model_copy(deep=True)
        self.cfg = self.config.settings
        self.providers = providers
        self.gateway = gateway
        self.verify_inputs = verify_inputs
        self.directory = directory
        self.snapshot = {**self.config.model_dump(mode="json"), "backend": deepcopy(backend)}
        self.fingerprint = digest(self.snapshot)

    def check(self):
        if (
            digest({**self.config.model_dump(mode="json"), "backend": self.snapshot["backend"]})
            != self.fingerprint
        ):
            raise ValueError("Configurazione mutata. Creare un nuovo controller")

    async def start(self, text: str, flow: Flow = "A", *, case: Case | None = None, run_id=None):
        self.check()
        if not text.strip():
            raise ValueError("Richiesta vuota")
        case = case or Case(intent_id="manual")
        case = Case.model_validate(case.model_dump())
        if self.verify_inputs:
            self.verify_inputs(case)
        if case.study != "ablation" and flow != "A":
            raise ValueError("k=0 usa solo il flusso A")
        if flow not in ("A", "B", "C", "D", "E"):
            raise ValueError("Flusso non riconosciuto")
        # Errori di configurazione prima di aprire una run o consumare chiamate.
        if hasattr(self.providers, "prepare"):
            self.providers.prepare(flow)
        if case.split == "test" and self.snapshot["backend"].get("mode") == "demo":
            raise ValueError("Demo esclusa dal test")
        state = WorkflowState(
            conversation=[Turn(role="user", text=text, source="initial")],
            budget=self.cfg.budget(flow),
        )
        run = Run(
            run_id=run_id or uuid4().hex,
            flow=flow,
            case=case,
            state=state,
            configuration=deepcopy(self.snapshot),
            fingerprint=self.fingerprint,
            final_k=self.cfg.final_k if case.study == "ablation" else self.cfg.k0_k,
        )
        with exclusive(self.directory, run.run_id):
            if path_for(self.directory, run.run_id).exists():
                raise FileExistsError(run.run_id)
            return await self._segment(run, "START")

    async def reply(self, run_id, text, *, disclosed=()):
        """Riprende soltanto uno snapshot in attesa, anche da un processo diverso."""
        self.check()
        with exclusive(self.directory, run_id):
            run = load_run(self.directory, run_id)
            if not run.question:
                raise ValueError("La sessione non è in WAITING_USER")
            if run.fingerprint != self.fingerprint or digest(run.configuration) != self.fingerprint:
                raise ValueError("Configurazione, software o indice cambiati")
            if hasattr(self.providers, "prepare"):
                self.providers.prepare(run.flow)
            ids = list(disclosed)
            if len(set(ids)) != len(ids) or set(ids) - set(run.case.requirement_ids):
                raise ValueError("Verificare gli ID dei requisiti comunicati")
            if not text.strip():
                raise ValueError("Risposta vuota")
            run.state.workflow_status = "RUNNING"
            run.disclosures.append(Disclosure(turn=len(run.state.conversation), ids=ids))
            run.state.conversation.append(Turn(role="user", text=text, source="reply"))
            return await self._segment(run, "USER_REPLY")

    def _record(self, run, actor, event, **details):
        s = run.state
        s.transitions.append(
            Event(
                sequence=len(s.transitions) + 1,
                actor=actor,
                event=event,
                budget=s.budget.model_copy(),
                details=details,
            )
        )
        run.updated_at = now()
        save_run(self.directory, run)

    async def _segment(self, run, event):
        started = perf_counter()
        self._record(run, "controller", event)
        try:
            await self._loop(run)
        except Exception as exc:  # noqa: BLE001 - confine tra singola sessione e campagna
            # Una violazione non diventa né una nuova decisione né una lista valida vuota.
            run.error = describe(exc)
            s = run.state
            s.workflow_status = "FAILED"
            s.final_status = "ERROR"
            s.termination_reason = "TECHNICAL_ERROR"
            s.final_answer = None
            run.rankings.pop("llm_pipeline_final", None)
            self._record(run, "controller", "FAIL", error=run.error, error_type=type(exc).__name__)
        finally:
            run.processing_ms += (perf_counter() - started) * 1000
            self._record(run, "controller", run.state.workflow_status)
        return run

    async def _invoke(self, run, role, arguments, fn, timeout):
        """Un’operazione logica può avere due tentativi fisici con gli stessi argomenti."""
        for n in range(1, 2 + self.cfg.transient_retries):
            call = Call(actor=role, attempt=n, arguments=deepcopy(arguments))
            run.calls.append(call)
            self._record(run, role, "CALL", call=len(run.calls))
            start = perf_counter()
            try:
                result = await asyncio.wait_for(fn(), timeout)
            except Exception as exc:
                call.duration_ms = (perf_counter() - start) * 1000
                call.error = describe(exc)
                call.transient = transient(exc)
                self._record(
                    run, role, "CALL_ERROR", call=len(run.calls), error_type=type(exc).__name__
                )
                if n > self.cfg.transient_retries or not call.transient:
                    raise
                await asyncio.sleep(self.cfg.retry_delay_seconds)
                continue
            call.duration_ms = (perf_counter() - start) * 1000
            return result, call

    async def _agent(self, run, role):
        agent = self.config.roles[role]
        data = context_for(role, run.state, run.final_k, self.cfg)
        kwargs = agent.arguments(data)
        provider = self.providers[role]
        response, call = await self._invoke(
            run, role, data, lambda: provider.generate_text(**kwargs), agent.profile.timeout_seconds
        )
        call.raw = response.text
        trace = response.trace
        call.trace = trace.model_dump(mode="json") if hasattr(trace, "model_dump") else dict(trace)
        try:
            result = OUTPUTS[role].model_validate_json(response.text)
            self._validate(run, role, result)
        except (ValueError, TypeError) as exc:
            call.error = describe(exc)
            self._record(run, role, "CONTRACT_ERROR", call=len(run.calls))
            raise
        self._record(
            run,
            role,
            "OUTPUT",
            call=len(run.calls),
            rationale=result.assessment if role == "validator" else result.rationale,
        )
        return result

    @staticmethod
    def _validate(run, role, result):
        s = run.state
        ids = []
        if role == "validator":
            ids = list(map(str, result.referenced_ids))
            if not s.candidates and result.validation_status != "INSUFFICIENT":
                raise ValueError("Diagnosi incompatibile con un pool vuoto")
        if role == "orchestrator":
            policy.strategic(s, result)
        if role == "answer":
            ids = [str(r.resource_id) for r in result.recommendations]
            if len(ids) > run.final_k:
                raise ValueError("Superato il limite delle raccomandazioni")
        unknown = set(ids) - s.candidates.keys()
        if unknown:
            raise ValueError(f"ID estranei ai candidati: {sorted(unknown)}")

    async def _retrieve(self, run, step):
        s = run.state
        if s.budget.budget_retrieve <= 0:
            raise ValueError("Budget retrieval terminato")
        k = self.cfg.retrieval_k if run.case.study == "ablation" else self.cfg.k0_k
        excluded = set(map(str, run.case.source_ids))
        filters = step.query.filters.native()
        if excluded:
            filters["_exclude_profile"] = sorted(excluded)
        args = {"query": step.query.semantic_query, "filters": filters, "limit": k}
        s.budget.budget_retrieve -= 1
        s.last_query = step.query
        (raw, trace), call = await self._invoke(
            run,
            "mcp",
            args,
            lambda: self.gateway.search_resources(**deepcopy(args)),
            self.cfg.mcp_timeout_seconds,
        )
        call.trace = trace.model_dump(mode="json") if hasattr(trace, "model_dump") else dict(trace)
        call.raw = raw.model_dump(mode="json") if hasattr(raw, "model_dump") else raw
        try:
            response = ResourceSearchResponse.model_validate(call.raw)
            hits = response.results
            if (
                response.query != args["query"]
                or response.returned_count != len(hits)
                or len(hits) > args["limit"]
                or response.pipeline.final_k < args["limit"]
                or bool(hits) != (response.status == "ok")
                or any(not str(h.resource_id).strip() or not h.title.strip() for h in hits)
                or [h.rank for h in hits] != list(range(1, len(hits) + 1))
                or len({str(h.resource_id) for h in hits}) != len(hits)
                or excluded.intersection(str(h.resource_id) for h in hits)
                or call.trace.get("ok") is False
            ):
                raise ValueError("Risposta MCP incoerente o limite del profilo troppo basso")
        except ValueError as exc:
            call.error = describe(exc)
            self._record(run, "mcp", "CONTRACT_ERROR", call=len(run.calls))
            raise
        valid = hits
        ids = [str(h.resource_id) for h in valid]
        new = [mid for mid in ids if mid not in s.candidates]
        number = len(s.searches) + 1
        for h, mid in zip(valid, ids):
            if mid not in s.candidates:
                s.candidates[mid] = Candidate(hit=h, search_numbers=[])
            s.candidates[mid].search_numbers.append(number)
        s.searches.append(
            Search(
                query=step.query,
                trigger=step.actor,
                response=response,
                eligible_ids=ids,
                new_ids=new,
            )
        )
        if run.flow == "A":
            run.rankings["llm_pipeline_retrieval"] = ids
        self._record(
            run,
            "mcp",
            "RETRIEVED",
            search=number,
            ids=ids,
            new_ids=new,
            excluded_ids=sorted(excluded),
        )

    def _pause(self, run, step):
        s = run.state
        if "CLARIFY" not in s.budget.allowed():
            raise ValueError("Chiarimento non consentito")
        s.budget.budget_clarify -= 1
        s.conversation.append(Turn(role="assistant", source=step.actor, text=step.question))
        s.workflow_status = "WAITING_USER"
        self._record(run, step.actor, "ASK", question=step.question)

    async def _loop(self, run):
        s = run.state
        elic = await self._agent(run, "elicitation")
        s.elicitations.append(elic)
        s.intent = elic.intent
        ask = elic.proposed_clarification
        options = ["RETRIEVE"]
        if "CLARIFY" in s.budget.allowed():
            options.append("CLARIFY")
        if ask and "CLARIFY" in options and not policy.already_asked(s, ask):
            step = Step(
                actor="elicitation",
                action="CLARIFY",
                question=ask,
                allowed=options,
                rationale=elic.rationale,
            )
        else:
            step = Step(
                actor="elicitation",
                action="RETRIEVE",
                query=elic.query,
                allowed=options,
                rationale=elic.rationale,
            )
        while True:
            s.decisions.append(step)
            self._record(run, step.actor, step.action, index=len(s.decisions))
            if step.action == "CLARIFY":
                return self._pause(run, step)
            if step.action == "FINISH":
                s.termination_reason = step.reason
                answer = await self._agent(run, "answer")
                s.final_answer = answer
                run.rankings["llm_pipeline_final"] = [
                    str(r.resource_id) for r in answer.recommendations
                ]
                s.final_status = answer.final_status
                s.workflow_status = "COMPLETED"
                return
            await self._retrieve(run, step)
            validation = await self._agent(run, "validator")
            s.validations.append(validation)
            if run.flow == "D":
                decision = await self._agent(run, "orchestrator")
                step = policy.strategic(s, decision)
            else:
                step = policy.automatic(s, self.cfg.budget(run.flow))
