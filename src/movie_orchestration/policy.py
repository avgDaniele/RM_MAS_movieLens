"""Azioni locali ammesse e ragione di arresto, indipendenti dai provider."""

from .contracts import Budget, Decision, Query, Step, WorkflowState


def normalize(text):
    return " ".join(text.casefold().split())


def signature(q: Query):
    f = q.filters.native()
    return normalize(q.semantic_query), {
        k: sorted(v) if isinstance(v, list) else v for k, v in f.items()
    }


def already_asked(state, question):
    return any(
        t.role == "assistant" and normalize(question) == normalize(t.text)
        for t in state.conversation
    )


def repeated(state, query):
    return any(signature(query) == signature(a.query) for a in state.searches)


def automatic(state: WorkflowState, initial: Budget) -> Step:
    v = state.validations[-1]
    actions = state.budget.allowed()

    def choose(action, why, **params):
        return Step(actor="controller", action=action, rationale=why, allowed=actions, **params)

    if v.validation_status == "SUFFICIENT":
        return choose("FINISH", "Diagnosi sufficiente", reason="OBJECTIVE_REACHED")
    question = v.proposed_clarification
    query = v.proposed_retrieval
    useful_q = bool(question and initial.budget_clarify and not already_asked(state, question))
    useful_r = bool(query and initial.retrieve_allowed and not repeated(state, query))
    if useful_q and "CLARIFY" in actions:
        return choose("CLARIFY", "Priorità al chiarimento proposto", question=question)
    if useful_r and "RETRIEVE" in actions:
        return choose("RETRIEVE", "Ricerca proposta dal Validator", query=query)
    if useful_q or useful_r:
        return choose(
            "FINISH", "Proposta applicabile bloccata dal budget", reason="BUDGET_EXHAUSTED"
        )
    return choose(
        "FINISH", "Nessuna proposta nuova consentita dal flusso", reason="NO_CORRECTIVE_ACTION"
    )


def strategic(state: WorkflowState, decision: Decision) -> Step:
    actions = state.budget.allowed()
    if decision.action not in actions:
        raise ValueError(f"Azione vietata: {decision.action}. Consentite: {actions}")
    if decision.reason == "STRATEGIC_FINISH" and len(actions) == 1:
        raise ValueError("Nessuna alternativa a FINISH")
    if decision.reason == "BUDGET_EXHAUSTED" and len(actions) == 3:
        raise ValueError("Nessun budget esaurito")
    return Step(actor="orchestrator", allowed=actions, **decision.model_dump())
