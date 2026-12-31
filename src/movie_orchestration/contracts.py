"""Contratti wire degli agenti e snapshot serializzabile del workflow v2."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from movie_rag.resource_models import ResourceSearchHit, ResourceSearchResponse

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Id = Text | int
Flow = Literal["A", "B", "C", "D", "E"]
Role = Literal["elicitation", "validator", "orchestrator", "answer"]
Reason = Literal[
    "OBJECTIVE_REACHED",
    "BUDGET_EXHAUSTED",
    "NO_CORRECTIVE_ACTION",
    "STRATEGIC_FINISH",
    "TECHNICAL_ERROR",
]
Action = Literal["RETRIEVE", "CLARIFY", "FINISH"]
Status = Literal["SUCCESS", "PARTIAL", "INSUFFICIENT"]
Positive = Annotated[int, Field(gt=0)]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Filters(Contract):
    min_year: Positive | None = Field(
        None,
        description="Anno minimo di uscita incluso.",
    )
    max_year: Positive | None = Field(
        None,
        description="Anno massimo di uscita incluso.",
    )
    min_runtime: Positive | None = Field(
        None,
        description="Durata minima in minuti inclusa.",
    )
    max_runtime: Positive | None = Field(
        None,
        description="Durata massima in minuti inclusa.",
    )
    languages: list[Annotated[str, StringConstraints(pattern="^[a-z]{2}$")]] = Field(
        default_factory=list,
        description=(
            "Lingue originali ammesse. Codici ISO 639-1 minuscoli"
        ),
    )
    countries: list[Annotated[str, StringConstraints(pattern="^[A-Z]{2}$")]] = Field(
        default_factory=list,
        description=(
            "Paesi di origine o produzione ammessi. Codici ISO 3166-1 alpha-2 maiuscoli. "
        ),
    )
    include_genres: list[Text] = Field(
        default_factory=list,
        description=(
            "Generi TMDb/MovieLens in inglese inclusi"
        ),
    )
    exclude_genres: list[Text] = Field(
        default_factory=list,
        description=(
                "Generi TMDb/MovieLens in inglese esclusi"
        ),
    )
    adult: bool | None = Field(
        None,
        description=(
            "se per adulti"
        ),
    )

    @model_validator(mode="after")
    def consistent(self):
        for key in ("year", "runtime"):
            lo, hi = getattr(self, "min_" + key), getattr(self, "max_" + key)
            if lo and hi and lo > hi:
                raise ValueError(f"Intervallo {key} non utilizzabile nel tool")
        if set(self.include_genres) & set(self.exclude_genres):
            raise ValueError("Genere contemporaneamente incluso ed escluso")
        return self

    def native(self):
        return {k: v for k, v in self.model_dump(exclude_none=True).items() if v != []}


class Query(Contract):
    semantic_query: Text = Field(
        description=(
            "Testo per una singola ricerca semantica nel catalogo"
        ),
    )
    filters: Filters = Field(
        description=(
            "Filtri della singola ricerca, combinati in AND tra campi diversi. Usa {} se assenti."
        ),
    )


class Intent(Contract):
    overall: Text = Field(
        description="Sintesi completa e aggiornata della richiesta nella lingua dell'utente.",
    )
    semantic_query: Text = Field(
        description="Sintesi dei temi e dei contenuti desiderati per l'intero intento.",
    )
    constraints: list[Text] = Field(
        description=(
            "Requisiti ed esclusioni espressi dall'utente"
        ),
    )
    ambiguities: list[Text] = Field(
        default_factory=list,
        description=(
            "Dubbi irrisolti che incidono sulla comprensione dell'intento o sulla scelta dei film."
        ),
    )


class Elicitation(Contract):
    intent: Intent = Field(
        description="Intento complessivo aggiornato alla luce della conversazione.",
    )
    query: Query = Field(
        description=(
            "Ricerca eseguibile sul catalogo"
        ),
    )
    rationale: Text = Field(
        description=(
            "Breve motivazione."
        ),
    )
    proposed_clarification: Text | None = Field(
        None,
        description="domanda da porre all'utente per precisare l'intento, oppure null.",
    )


class Validation(Contract):
    validation_status: Literal["SUFFICIENT", "PARTIAL", "INSUFFICIENT"] = Field(
        description=(
            "Adeguatezza dei candidati cumulati rispetto all'intento noto."
        ),
    )
    assessment: Text = Field(
        description=(
            "Diagnosi sintetica degli aspetti soddisfatti, delle lacune e delle loro cause."
        ),
    )
    referenced_ids: list[Id] = Field(
        default_factory=list,
        description=(
            "resource_id dei candidati richiamati nella diagnosi. Lista vuota se non ne citi."
        ),
    )
    proposed_clarification: Text | None = Field(
        None,
        description=(
            "domanda da porre all'utente per precisare l'intento, oppure null."
        ),
    )
    proposed_retrieval: Query | None = Field(
        None,
        description=(
            "Ricerca eseguibile sul catalogo"
        ),
    )


class Decision(Contract):
    action: Action = Field(
        description="Unica azione scelta tra quelle presenti in allowed.",
    )
    question: Text | None = Field(
        None,
        description=(
            "Domanda da porre all'utente. Obbligatoria solo con CLARIFY, altrimenti null."
        ),
    )
    query: Query | None = Field(
        None,
        description="Ricerca da eseguire. Obbligatoria solo con RETRIEVE, altrimenti null.",
    )
    reason: Literal["OBJECTIVE_REACHED", "BUDGET_EXHAUSTED", "STRATEGIC_FINISH"] | None = Field(
        None,
        description="Motivo di arresto. Obbligatorio solo con FINISH, altrimenti null.",
    )
    rationale: Text = Field(
        description=(
            "Breve giustificazione dell'azione in base allo stato e al beneficio atteso."
        ),
    )

    @model_validator(mode="after")
    def parameters(self):
        provided = {
            k
            for k, v in {
                "RETRIEVE": self.query,
                "CLARIFY": self.question,
                "FINISH": self.reason,
            }.items()
            if v is not None
        }
        if provided != {self.action}:
            raise ValueError("Specificare esclusivamente il parametro dell’azione scelta")
        return self


class Recommendation(Contract):
    resource_id: Id = Field(
        description="Identificativo copiato dal campo resource_id del candidato scelto.",
    )
    explanation: Text = Field(
        description="Motivo specifico della scelta, basato sui dati del film e sull'intento.",
    )


class Answer(Contract):
    recommendations: list[Recommendation] = Field(
        description=(
            "Lista ordinata di candidati distinti, al massimo requested_k. Può essere vuota."
        ),
    )
    limitations: list[Text] = Field(
        description=(
            "Limiti della risposta, requisiti scoperti o incertezze rilevanti. Lista vuota se assenti."
        ),
    )
    final_status: Status = Field(
        description=(
            "SUCCESS per una risposta adeguata, "
            "PARTIAL per consigli utili ma incompleti, "
            "INSUFFICIENT se non puoi dare consigli attendibili. o se lista vuota"
        ),
    )
    answer: Text = Field(
        description=(
            "Risposta completa destinata all'utente, coerente con la lista e i limiti dichiarati."
        ),
    )
    rationale: Text = Field(
        description="Breve motivazione interna dell'esito complessivo della selezione.",
    )

    @model_validator(mode="after")
    def grounded(self):
        ids = [str(x.resource_id) for x in self.recommendations]
        if len(set(ids)) != len(ids):
            raise ValueError("ID duplicati nella risposta")
        if not ids and self.final_status != "INSUFFICIENT":
            raise ValueError("Una lista vuota richiede INSUFFICIENT")
        return self


OUTPUTS = {
    "elicitation": Elicitation,
    "validator": Validation,
    "orchestrator": Decision,
    "answer": Answer,
}


class Budget(Contract):
    budget_clarify: int = Field(ge=0)
    budget_retrieve: int = Field(ge=0)
    retrieve_allowed: bool

    def allowed(self) -> list[str]:
        actions = ["FINISH"]
        if self.budget_retrieve:
            if self.budget_clarify:
                actions.append("CLARIFY")
            if self.retrieve_allowed:
                actions.append("RETRIEVE")
        return actions


class Turn(Contract):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1)
    source: str


class Search(Contract):
    query: Query
    trigger: Text
    response: ResourceSearchResponse
    eligible_ids: list[str]
    new_ids: list[str]


class Candidate(Contract):
    hit: ResourceSearchHit
    search_numbers: list[int]


class Step(Contract):
    actor: Text
    action: Action
    question: str | None = None
    query: Query | None = None
    reason: Reason | None = None
    rationale: Text
    allowed: list[str]


class Event(Contract):
    sequence: int
    at: str = Field(default_factory=now)
    actor: str
    event: str
    budget: Budget
    details: dict[str, Any]


class Call(Contract):
    actor: str
    attempt: int
    started_at: str = Field(default_factory=now)
    duration_ms: float = 0.0
    arguments: dict[str, Any]
    raw: Any = None
    trace: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    transient: bool = False


class WorkflowState(Contract):
    intent: Intent | None = None
    last_query: Query | None = None
    conversation: list[Turn]
    searches: list[Search] = Field(default_factory=list)
    candidates: dict[str, Candidate] = Field(default_factory=dict)
    elicitations: list[Elicitation] = Field(default_factory=list)
    validations: list[Validation] = Field(default_factory=list)
    decisions: list[Step] = Field(default_factory=list)
    transitions: list[Event] = Field(default_factory=list)
    budget: Budget
    workflow_status: Literal["RUNNING", "WAITING_USER", "COMPLETED", "FAILED"] = "RUNNING"
    final_status: Status | Literal["ERROR"] | None = None
    termination_reason: Reason | None = None
    final_answer: Answer | None = None


class Case(Contract):
    """Metadati privati. Il controller non serializza questo oggetto nei prompt."""

    study: Literal["ablation", "1A", "1B", "1C"] = "ablation"
    intent_id: Text
    category: str = ""
    split: Literal["debug", "pilot", "validation", "test"] = "debug"
    variant: Literal["full", "partial", "text"] = "full"
    repetition: int = Field(default=1, ge=1)
    participant_id: str | None = None
    source_ids: list[Id] = Field(default_factory=list)
    initial_ids: list[Text] = Field(default_factory=list)
    requirement_ids: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check(self):
        if self.study in ("1A", "1B"):
            if len(self.source_ids) != 10 or len(set(map(str, self.source_ids))) != 10:
                raise ValueError("1A/1B richiedono dieci ID sorgente distinti")
        elif self.source_ids:
            raise ValueError("Esclusioni di profilo riservate a 1A/1B")
        if (self.study == "ablation") == (self.variant == "text"):
            raise ValueError("Usare full/partial per ablation, text per k=0")
        for ids in [self.initial_ids, self.requirement_ids]:
            if len(ids) != len(set(ids)):
                raise ValueError("Requisiti ripetuti")
        if not set(self.initial_ids) <= set(self.requirement_ids):
            raise ValueError("Requisiti iniziali sconosciuti")
        if self.variant == "full" and set(self.initial_ids) != set(self.requirement_ids):
            raise ValueError("Full deve comunicare tutti i requisiti")
        return self


class Disclosure(Contract):
    turn: int
    ids: list[str]


class Run(Contract):
    schema_version: Literal["ae/2"] = "ae/2"
    run_id: Annotated[str, StringConstraints(pattern="^[a-zA-Z0-9_-]{1,100}$")]
    flow: Flow
    case: Case
    state: WorkflowState
    configuration: dict[str, Any]
    fingerprint: str
    final_k: int
    disclosures: list[Disclosure] = Field(default_factory=list)
    calls: list[Call] = Field(default_factory=list)
    started_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    processing_ms: float = 0.0
    error: str | None = None
    rankings: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def communicated(self):
        return set(self.case.initial_ids).union(*(d.ids for d in self.disclosures))

    @property
    def question(self):
        if self.state.workflow_status == "WAITING_USER":
            return self.state.conversation[-1].text
        return None
