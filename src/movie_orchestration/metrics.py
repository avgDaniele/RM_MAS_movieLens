"""Valutazione esterna. Niente richieste LLM. None indica una misura non definita."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import pandas as pd

from movie_rag.evaluation import dcg_at_k
from movie_rag.recommendation_benchmark import KEYS, evaluate_rankings

from .contracts import Run
from .experiments import Card


def ratio(a, b):
    return a / b if b else None


def process(run: Run):
    s, c = run.state, run.case
    n = len(run.rankings.get("llm_pipeline_final", []))
    completed = s.workflow_status == "COMPLETED"
    llm = [call for call in run.calls if call.actor != "mcp"]
    counts = Counter(call.actor for call in run.calls)
    missing = set(c.requirement_ids) - set(c.initial_ids)
    rows = [len(h.eligible_ids) for h in s.searches]
    unique = [len(h.new_ids) for h in s.searches]
    metrics = {
        "run_id": run.run_id,
        "study": c.study,
        "split": c.split,
        "intent_id": c.intent_id,
        "category": c.category,
        "participant_id": c.participant_id,
        "flow": run.flow,
        "variant": c.variant,
        "repetition": c.repetition,
        "configuration": run.fingerprint,
        "workflow": s.workflow_status,
        "status": s.final_status,
        "reason": s.termination_reason,
        "completed": completed,
        "failed": s.workflow_status == "FAILED",
        "insufficient": s.final_status == "INSUFFICIENT",
        "budget_exhausted": s.termination_reason == "BUDGET_EXHAUSTED",
        "empty": (n == 0 if completed else None),
        "n_returned": n if completed else None,
        "fill_rate": n / run.final_k if completed else None,
        "information_acquisition": ratio(len(missing & run.communicated), len(missing)),
        "communicated": sorted(run.communicated),
        "llm_calls": len(llm),
        "mcp_calls": counts["mcp"],
        "retrievals": run.configuration["settings"]["max_retrievals"] - s.budget.budget_retrieve
        if run.flow != "A"
        else 1 - s.budget.budget_retrieve,
        "clarifications": sum(t.role == "assistant" for t in s.conversation),
        "retries": sum(call.attempt > 1 for call in run.calls),
        "actions": [d.action for d in s.decisions],
        "unique_candidates": len(s.candidates),
        "new_per_search": unique,
        "novelty": [ratio(a, b) for a, b in zip(unique, rows)],
        "redundant_fraction": ratio(sum(rows) - sum(unique), sum(rows)),
        "processing_ms": run.processing_ms,
        "llm_ms": sum(x.duration_ms for x in llm),
        "mcp_ms": sum(x.duration_ms for x in run.calls if x.actor == "mcp"),
    }
    for role in ("elicitation", "validator", "orchestrator", "answer"):
        metrics[role + "_calls"] = counts[role]
    for key in ["input_tokens", "output_tokens", "total_tokens"]:
        values = [(call.trace.get("usage") or call.trace).get(key) for call in llm]
        metrics[key + "_known"] = sum(x for x in values if x is not None)
        metrics[key] = None if None in values else sum(values)
        metrics[key + "_missing_calls"] = values.count(None)
    return metrics


def maximum(scores):
    """Massimo certo: un 2 domina anche UNKNOWN. Nessun film copre zero."""
    if 2 in scores:
        return 2
    if None in scores:
        return None
    return max(scores, default=0)


def rank_metrics(ranking, judgments, k):
    """Giudizi 0/1/2, guadagno 2^rel-1. Ideale unico per intento su tutto il pool."""
    if len(ranking) > k or len(set(ranking)) != len(ranking):
        raise ValueError("Ranking non valido")
    if not set(ranking) <= set(judgments):
        raise ValueError("Ranking fuori pool")
    if any(v not in (0, 1, 2, None) for v in judgments.values()):
        raise ValueError("Giudizio fuori scala")
    ordered = [judgments[mid] for mid in ranking]
    values = list(judgments.values())
    unknown = ordered.count(None)
    dcg = dcg_at_k(sorted(values, reverse=True), k) if None not in values else None
    return {
        f"ndcg@{k}": dcg_at_k(ordered, k) / dcg if dcg else None,
        f"precision@{k}": None if unknown else sum(x >= 1 for x in ordered) / k,
        "mean_global": mean(ordered) / 2 if ordered and not unknown else None,
        "unknown_ranked": unknown,
        "unknown_pool": values.count(None),
        "n_returned": len(ranking),
        "fill_rate": len(ranking) / k,
    }


def view_metrics(ranking, requirements, judgments):
    """ITEM considera il gruppo LIST come un solo OR. La copertura ne mantiene le categorie."""
    items = [r.id for r in requirements if r.scope == "ITEM"]
    categories = [r.id for r in requirements if r.scope == "LIST"]
    semantic = [r.id for r in requirements if not r.alternatives]
    keys = items + categories
    by_item = []
    relevance = []
    for mid in ranking:
        row = judgments[mid]
        if any(row[key] not in (0, 1, 2, None) for key in keys):
            raise ValueError("Attesi giudizi 0,1,2 o None")
        if any(r.alternatives and row[r.id] == 1 for r in requirements):
            raise ValueError("Un requisito strutturato è binario")
        individual = [row[i] for i in items]
        if categories:
            individual.append(maximum([row[i] for i in categories]))
        by_item.append(individual)
        if semantic:
            vals = [row[i] for i in semantic]
            relevance.append(None if None in vals else mean(vals) / 2)
    flat = [value for group in by_item for value in group]
    maxima = [maximum([judgments[mid][key] for mid in ranking]) for key in keys]
    # Per presenza LIST un solo voto 1 è già prova, anche con altri giudizi ignoti.
    absent = []
    for key in categories:
        scores = [judgments[mid][key] for mid in ranking]
        absent.append(0 if any(x in (1, 2) for x in scores) else None if None in scores else 1)
    return {
        "semantic": mean(relevance) if relevance and None not in relevance else None,
        "coverage": mean(maxima) / 2 if maxima and None not in maxima else None,
        "item_cvr": ratio(sum(0 in g for g in by_item), len(ranking)) if keys else None,
        "item_requirement_violation_rate": ratio(flat.count(0), len(flat)),
        "item_unknown_pairs": flat.count(None),
        "item_pairs": len(flat),
        "item_unknown_films": sum(None in g and 0 not in g for g in by_item),
        "list_cvr": ratio(sum(absent), len(absent)) if None not in absent else None,
        "list_unknown": absent.count(None),
        "list_categories": len(categories),
        "coverage_unknown": maxima.count(None),
    }


def evaluate_run(run: Run, card: Card, judgments):
    """judgments = {resource_id stringa: {id_requisito: voto, 'R.G': voto}}."""
    c = run.case
    if (
        c.study != "ablation"
        or c.intent_id != card.intent_id
        or c.requirement_ids != card.ids
        or c.initial_ids != (card.ids if c.variant == "full" else card.partial_ids)
        or run.state.conversation[0].text != getattr(card, c.variant)
    ):
        raise ValueError("Scheda e sessione non corrispondono")
    result = process(run)
    if not result["completed"]:
        return result
    ranking = run.rankings["llm_pipeline_final"]
    rg = {mid: row["R.G"] for mid, row in judgments.items()}
    result.update(rank_metrics(ranking, rg, run.final_k))
    for label, requirements in (
        ("full", card.requirements),
        ("communicated", [r for r in card.requirements if r.id in run.communicated]),
    ):
        result.update(
            {label + "_" + k: v for k, v in view_metrics(ranking, requirements, judgments).items()}
        )
    return result


def rates(frame):
    """Esiti per flusso e variante. Riportare l'N delle due diverse popolazioni."""
    terminal = frame[frame.workflow.isin(["FAILED", "COMPLETED"])]
    result = []
    for key, group in terminal.groupby(["study", "split", "variant", "flow", "repetition"]):
        valid = group[group.completed]
        result.append(
            dict(
                zip(["study", "split", "variant", "flow", "repetition"], key),
                n_terminal=len(group),
                n_completed=len(valid),
                completion_rate=group.completed.mean(),
                error_rate=group.failed.mean(),
                empty_result_rate=valid["empty"].mean(),
                insufficient_rate=valid.insufficient.mean(),
                budget_exhaustion_rate=valid.budget_exhausted.mean(),
            )
        )
    return pd.DataFrame(result)


def paired_de(frame, metric, *, include_repeats=False):
    """Una differenza per intento e variante. Le coppie incomplete restano visibili."""
    sub = frame[frame.flow.isin(["D", "E"])].copy()
    if not include_repeats:
        sub = sub[sub.repetition == 1]
    if sub.configuration.nunique() != 1 or set(sub.study) != {"ablation"}:
        raise ValueError("Selezionare un'unica configurazione di ablation")
    keys = ["split", "variant", "intent_id", "repetition", "flow"]
    if sub.duplicated(keys).any():
        raise ValueError("Repliche duplicate")
    if metric not in ("processing_ms", "llm_calls", "mcp_calls", "clarifications", "total_tokens"):
        sub.loc[~sub.completed, metric] = float("nan")
    sub[metric] = pd.to_numeric(sub[metric])
    rows = sub.groupby(keys[:3] + ["flow"])[metric].mean().unstack().reindex(columns=["D", "E"])
    rows["D_minus_E"] = rows.D - rows.E
    return rows.reset_index()


def k0_ratings(run, *, fixed, extra, private_profile, catalog_ids=None, baselines=None):
    """1A, solo post-esecuzione. Riutilizza l'evaluator storico SENZA il profilo nel GT B."""
    case = run.case
    if case.study not in ("1A", "1B") or run.state.workflow_status != "COMPLETED":
        raise ValueError("Richiesta una sessione ricostruita completa")
    sid = case.intent_id

    def subset(frame):
        part = frame[frame.scenario_id.astype(str) == sid].copy()
        part["scenario_id"] = sid
        return part

    fixed, extra, profile = map(subset, (fixed, extra, private_profile))
    sources = set(map(int, case.source_ids))
    if (
        len(sources) != 10
        or len(profile) != 10
        or set(profile.movieId.astype(int)) != sources
        or len(fixed) != 20
        or sources & (set(fixed.movieId.astype(int)) | set(extra.movieId.astype(int)))
    ):
        raise ValueError("Profilo, sorgenti e holdout incoerenti")
    rankings = dict(run.rankings)
    if baselines:
        if set(baselines) & set(rankings):
            raise ValueError("Nomi di ranking duplicati")
        rankings.update(baselines)
    records = []
    rows = []
    for model, ids in rankings.items():
        key = {"scenario_id": sid, "k": 0, "model": model}
        if sources & set(map(int, ids)):
            raise ValueError("Film sorgente presente nel ranking")
        records.append(dict(**key, status="completed" if len(ids) else "no_results"))
        rows.extend(dict(**key, rank=i, movieId=int(mid)) for i, mid in enumerate(ids, 1))
    records = pd.DataFrame(records)
    scores = evaluate_rankings(
        pd.DataFrame(rows, columns=KEYS + ["rank", "movieId"]),
        fixed=fixed,
        extra=extra,
        private_profile=profile.iloc[:0],
        catalog_ids=catalog_ids,
        expected_keys=records[KEYS],
        run_records=records,
    )
    scores["run_id"] = run.run_id
    return scores
