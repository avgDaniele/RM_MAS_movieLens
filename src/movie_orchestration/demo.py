"""Fixture deterministica per provare le transizioni. Non misura la qualità dei modelli."""

import json
from types import SimpleNamespace

from movie_rag.resource_models import (
    PipelineInfo,
    ResourceSearchHit,
    ResourceSearchResponse,
)

from .controller import Controller


def query(text):
    return {"semantic_query": text, "filters": {}}


class DemoProvider:
    async def generate_text(self, *, agent, user_prompt, **kwargs):
        data = json.loads(user_prompt)
        if agent == "elicitation":
            answered = len(data["conversation"]) > 1
            text = data["conversation"][-1]["text"]
            result = {
                "intent": {"overall": text, "semantic_query": "memory", "constraints": []},
                "query": query("memory after reply" if answered else "memory"),
                "rationale": "Uso la richiesta ricevuta.",
            }
        elif agent == "validator":
            first = data["last_search"]["query"]["semantic_query"] == "memory"
            result = {
                "validation_status": "PARTIAL" if first else "SUFFICIENT",
                "assessment": "Prima ricerca incompleta." if first else "Copertura adeguata.",
                "proposed_clarification": "Quale aspetto ti interessa?" if first else None,
                "proposed_retrieval": query("memory and identity") if first else None,
            }
        elif agent == "orchestrator":
            if len(data["search_history"]) == 1 and "RETRIEVE" in data["allowed"]:
                result = {
                    "action": "RETRIEVE",
                    "query": query("identity and recollection"),
                    "rationale": "Esploro un secondo tema.",
                }
            else:
                result = {
                    "action": "FINISH",
                    "reason": "OBJECTIVE_REACHED",
                    "rationale": "Scelta sufficiente.",
                }
        else:
            recs = [
                {"resource_id": h["resource_id"], "explanation": h["title"]}
                for h in reversed(data["candidates"])
            ][: data["requested_k"]]
            result = {
                "recommendations": recs,
                "limitations": ["Esempio sintetico."],
                "final_status": "SUCCESS" if recs else "INSUFFICIENT",
                "answer": "Demo locale.",
                "rationale": "Mostro gli ultimi candidati.",
            }
        return SimpleNamespace(text=json.dumps(result), trace={"provider": "demo", "usage": {}})


class DemoGateway:
    async def search_resources(self, *, query, filters, limit):
        base = 0 if query == "memory" else 5
        blocked = set(filters.get("_exclude_profile", []))
        ids = [
            j for j in range(base + 1, base + limit + len(blocked) + 1) if str(j) not in blocked
        ][:limit]
        hits = [
            ResourceSearchHit(
                rank=i,
                resource_id=mid,
                title=f"Film demo {mid}",
                text="A fictional story about memory.",
                score=1 / i,
                metadata={"year": 1995 + mid, "countries": ["IT" if mid % 2 else "FR"]},
            )
            for i, mid in enumerate(ids, 1)
        ]
        return ResourceSearchResponse(
            status="ok",
            query=query,
            pipeline=PipelineInfo(
                profile_id="demo",
                retriever="demo",
                candidate_k=limit,
                final_k=limit,
                rerank_enabled=False,
            ),
            returned_count=len(hits),
            results=hits,
        ), {"ok": True, "tool": "search_resources"}


def demo_controller(config, directory):
    return Controller(
        config,
        {role: DemoProvider() for role in config.roles},
        DemoGateway(),
        directory=directory,
        backend={"mode": "demo", "fixture": "v1"},
    )
