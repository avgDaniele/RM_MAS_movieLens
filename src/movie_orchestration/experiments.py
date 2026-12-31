"""Schede private, piano appaiato e ripresa controllata delle campagne."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from movie_rag.recommendation_benchmark import digest, write_json_once

from .contracts import Case, Contract, Filters, Flow, Text
from .storage import load_run, path_for


class Requirement(Contract):
    id: Text
    description: Text
    scope: Literal["ITEM", "LIST"] = "ITEM"
    # Nessun filtro: giudizio semantico umano. Altrimenti OR inclusivo tra alternative.
    alternatives: list[Filters] = Field(default_factory=list)

    @model_validator(mode="after")
    def check(self):
        if self.id in (
            "R.G",
            "interest",
            "seen",
            "intent_id",
            "resource_id",
            "title",
            "text",
            "metadata",
            "full",
        ):
            raise ValueError(f"Nome riservato {self.id}")
        if any(len(f.native()) != 1 for f in self.alternatives):
            raise ValueError("Un solo predicato atomico per alternativa")
        return self


class Card(Contract):
    intent_id: Text
    category: Text
    full: Text
    partial: Text
    partial_ids: list[Text]
    requirements: list[Requirement] = Field(min_length=1)
    repeat_de: bool = False

    @property
    def ids(self):
        return [r.id for r in self.requirements]

    @model_validator(mode="after")
    def valid(self):
        if len(set(self.ids)) != len(self.ids) or len(self.partial_ids) != len(
            set(self.partial_ids)
        ):
            raise ValueError("ID requisiti duplicati")
        if not set(self.partial_ids) < set(self.ids):
            raise ValueError("partial_ids deve essere un sottoinsieme proprio")
        return self


class Job(Contract):
    case: Case
    flow: Flow
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid(self):
        if not self.text.strip() or (self.case.study != "ablation" and self.flow != "A"):
            raise ValueError("Testo o flusso non ammesso")
        return self

    @property
    def key(self):
        c = self.case
        return (c.study, c.split, c.intent_id, c.variant, self.flow, c.repetition)

    @property
    def run_id(self):
        return f"{self.flow}_{self.case.variant}_{digest(self.key)[:24]}"


def read_cards(path):
    import json

    cards = [Card.model_validate(row) for row in json.loads(Path(path).read_text(encoding="utf-8"))]
    if not cards or len({c.intent_id for c in cards}) != len(cards):
        raise ValueError("Schede assenti o ID intento duplicati")
    return cards


def ablation_plan(cards, split="pilot"):
    """Due repliche aggiuntive solo D/E per le schede preselezionate nel test."""
    cards = list(cards)
    if len({c.intent_id for c in cards}) != len(cards):
        raise ValueError("ID intento duplicato")
    result = []
    for repeat in range(1, 4):
        for c in cards:
            if repeat > 1 and not (c.repeat_de and split == "test"):
                continue
            for variant in ("full", "partial"):
                for flow in "ABCDE" if repeat == 1 else "DE":
                    case = Case(
                        intent_id=c.intent_id,
                        category=c.category,
                        split=split,
                        variant=variant,
                        repetition=repeat,
                        requirement_ids=c.ids,
                        initial_ids=c.ids if variant == "full" else c.partial_ids,
                    )
                    result.append(Job(text=getattr(c, variant), flow=flow, case=case))
    return result


def k0_job(
    scenario_id,
    text,
    *,
    source_ids=(),
    study="1A",
    split="validation",
    participant_id=None,
    category="",
):
    """Riceve la stringa già generata o spontanea. Non legge rating né modifica il testo."""
    return Job(
        text=text,
        flow="A",
        case=Case(
            study=study,
            intent_id=str(scenario_id),
            variant="text",
            split=split,
            category=category,
            source_ids=[str(i) for i in source_ids],
            participant_id=participant_id,
        ),
    )


def bind_campaign(app, jobs, *, cards=()):
    """Non include i target di valutazione nei dati inviati al controller."""
    jobs = list(jobs)
    if not jobs or len({job.key for job in jobs}) != len(jobs):
        raise ValueError("Piano vuoto o con repliche duplicate")
    if len({j.case.split for j in jobs}) != 1:
        raise ValueError("Usare directory distinte per split")
    if jobs[0].case.split == "test" and app.snapshot["backend"].get("mode") == "demo":
        raise ValueError("Test non ammesso in demo")
    app.check()
    if hasattr(app.providers, "prepare"):
        for flow in {job.flow for job in jobs}:
            app.providers.prepare(flow)
    if app.verify_inputs:
        for job in jobs:
            app.verify_inputs(job.case)
    meta = {
        "fingerprint": app.fingerprint,
        "configuration": app.snapshot,
        "cards": [c.model_dump(mode="json") for c in cards],
        "jobs": [j.model_dump(mode="json") for j in jobs],
    }
    folder = Path(app.directory)
    path = folder / "plan" / "manifest.json"
    if not path.exists() and any(folder.glob("*.json")):
        raise FileExistsError("Usare una directory vuota per iniziare la campagna")
    write_json_once(path, meta)
    return jobs


async def campaign(app, jobs, *, cards=(), operator=None, max_new=None):
    """Generatore asincrono. Non rilancia FAILED o COMPLETED. Un crash resta ispezionabile.

    operator(job, run) è una coroutine privata che restituisce (risposta, ID rivelati).
    Senza operatore, una pausa viene restituita al chiamante e si passa al job successivo.
    """
    count = 0
    for job in bind_campaign(app, jobs, cards=cards):
        if path_for(app.directory, job.run_id).exists():
            run = load_run(app.directory, job.run_id)
            if (
                run.fingerprint != app.fingerprint
                or run.case != job.case
                or run.flow != job.flow
                or run.state.conversation[0].text != job.text
            ):
                raise ValueError(f"Snapshot incompatibile: {job.run_id}")
            if run.state.workflow_status == "RUNNING":
                raise RuntimeError(f"Sessione interrotta da verificare: {job.run_id}")
        else:
            if max_new is not None and count >= max_new:
                break
            run = await app.start(job.text, job.flow, case=job.case, run_id=job.run_id)
            count += 1
        while run.question and operator:
            reply, ids = await operator(job, run)
            run = await app.reply(job.run_id, reply, disclosed=ids)
        yield run
