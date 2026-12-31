"""Pooling cieco e valutazione delle schede. Separato dal runtime LLM."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .metrics import evaluate_run, maximum, rank_metrics

FLAGS = ("seen", "sufficient_info")
BASE = ["intent_id", "resource_id", "full", "title", "text", "metadata"]


def predicate_score(predicate, metadata):
    """Valuta un singolo predicato sui metadati, senza usare i filtri dell'agente."""
    ((op, target),) = predicate.native().items()
    key = {"languages": "language", "include_genres": "genres", "exclude_genres": "genres"}.get(
        op, op
    )
    key = key.removeprefix("min_").removeprefix("max_")
    value = metadata.get(key)
    if value is None or value in ("", []):
        return None
    if op.startswith(("min_", "max_")):
        if type(value) not in (int, float) or value <= 0:
            return None
        ok = value >= target if op.startswith("min_") else value <= target
    elif op == "adult":
        if type(value) is not bool:
            return None
        ok = value == target
    else:
        values = value if isinstance(value, list) else [value]
        ok = bool(set(values) & set(target))
        if op == "exclude_genres":
            ok = not ok
    return 2 if ok else 0


def structured(req, metadata):
    return maximum([predicate_score(f, metadata) for f in req.alternatives])


def _row(sid, mid, text, hit):
    return {
        "intent_id": sid,
        "resource_id": mid,
        "full": text,
        "title": hit.title,
        "text": hit.text,
        "metadata": json.dumps(hit.metadata, ensure_ascii=False, sort_keys=True),
    }


def _add(pool, row):
    key = row["resource_id"]
    if key in pool and pool[key] != row:
        raise ValueError(f"Metadati incompatibili per {key}")
    pool[key] = row


def blind_pool(card, runs, *, seed=42):
    """Unione dei soli output finali su full, partial e repliche. Un file per intento."""
    pool = {}
    configs = set()
    splits = set()
    for run in runs:
        if run.case.intent_id != card.intent_id:
            continue
        if run.case.study != "ablation" or run.case.requirement_ids != card.ids:
            raise ValueError("Scheda/benchmark incoerenti")
        configs.add(run.fingerprint)
        splits.add(run.case.split)
        if run.state.workflow_status != "COMPLETED":
            continue
        for mid in run.rankings["llm_pipeline_final"]:
            hit = run.state.candidates[mid].hit
            row = _row(card.intent_id, mid, card.full, hit)
            for req in card.requirements:
                row[req.id] = ""
                if req.alternatives:
                    value = structured(req, hit.metadata)
                    row[req.id] = "UNKNOWN" if value is None else str(value)
            row["R.G"] = ""
            _add(pool, row)
    if len(configs) > 1 or len(splits) > 1:
        raise ValueError("Non mescolare configurazioni o split")
    rows = list(pool.values())
    random.Random(seed).shuffle(rows)
    return rows


def write_csv(path, rows, *, columns=None):
    """Nessuna sovrascrittura dei giudizi esistenti."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns or (list(rows[0]) if rows else BASE + ["relevance"])
        )
        writer.writeheader()
        writer.writerows(rows)


def export_card(path, card, runs, *, seed=42):
    """Le intestazioni contengono le rubriche per evitare una tabella di lookup separata."""
    rows = blind_pool(card, runs, seed=seed)
    names = {req.id: f"{req.id} | {req.description}" for req in card.requirements}
    write_csv(
        path,
        [{names.get(k, k): v for k, v in row.items()} for row in rows],
        columns=BASE + list(names.values()) + ["R.G"],
    )


def read_judgments(path, expected_rows, fields, *, aliases=None, subset=False):
    """UNKNOWN va esplicitato, una cella vuota significa annotazione ancora incompleta."""
    expected = {row["resource_id"]: row for row in expected_rows}
    labels = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            mid = record["resource_id"]
            if mid in labels or mid not in expected:
                raise ValueError(f"ID estraneo o duplicato: {mid}")
            if any(record[key] != str(expected[mid][key]) for key in BASE):
                raise ValueError(f"Identità, richiesta o scheda modificata per {mid}")
            labels[mid] = {}
            for key in fields:
                v = record[(aliases or {}).get(key, key)].strip().upper()
                allowed = ("YES", "NO", "UNKNOWN") if key in FLAGS else ("0", "1", "2", "UNKNOWN")
                if v not in allowed:
                    raise ValueError(f"Compilare {mid}/{key} con {allowed}")
                if expected[mid].get(key) and expected[mid][key] != v:
                    raise ValueError(f"Giudizio automatico modificato per {mid}/{key}")
                labels[mid][key] = None if v == "UNKNOWN" else v if key in FLAGS else int(v)
    if not subset and set(expected) != set(labels):
        raise ValueError("Pool incompleto")
    return labels


def read_card(path, card, runs, *, subset=False):
    return read_judgments(
        path,
        blind_pool(card, runs),
        card.ids + ["R.G"],
        subset=subset,
        aliases={r.id: f"{r.id} | {r.description}" for r in card.requirements},
    )


def score_card(path, card, runs):
    runs = [r for r in runs if r.case.intent_id == card.intent_id]
    labels = read_card(path, card, runs)
    return [evaluate_run(run, card, labels) for run in runs]


def k0_pool(run, baselines, catalog, *, seed=42):
    """1B/1C. catalog indicizzato per ID stringa, con ResourceDocument o ResourceSearchHit."""
    if run.case.study not in ("1A", "1B", "1C") or run.state.workflow_status != "COMPLETED":
        raise ValueError("Sessione k=0 incompleta")
    if set(baselines) != {"most_popular", "gte_direct"}:
        raise ValueError("Attesi i due ranking di baseline")
    pool = {}
    normalized = {}
    for name, ids in {**baselines, **run.rankings}.items():
        ids = list(map(str, ids))
        if (
            len(set(ids)) != len(ids)
            or len(ids) > 10
            or set(ids) & set(map(str, run.case.source_ids))
        ):
            raise ValueError("Ranking non valido o contaminato")
        normalized[name] = ids
        for mid in ids:
            row = _row(run.case.intent_id, mid, run.state.conversation[0].text, catalog[mid])
            row["relevance"] = ""
            if run.case.study == "1C":
                row.update(interest="", seen="", sufficient_info="")
            _add(pool, row)
    rows = list(pool.values())
    random.Random(seed).shuffle(rows)
    return rows, normalized


def score_k0(path, run, baselines, catalog):
    rows, rankings = k0_pool(run, baselines, catalog)
    dims = ["relevance"] + (["interest"] if run.case.study == "1C" else [])
    labels = read_judgments(path, rows, dims + (list(FLAGS) if "interest" in dims else []))
    return [
        dict(
            run_id=run.run_id,
            scenario_id=run.case.intent_id,
            model=model,
            dimension=dim,
            category=run.case.category,
            participant_id=run.case.participant_id,
            **{
                f"{flag}_{value or 'unknown'}".lower(): sum(labels[i][flag] == value for i in ids)
                for flag in FLAGS
                if "interest" in dims
                for value in ("YES", "NO", None)
            },
            **rank_metrics(ids, {k: v[dim] for k, v in labels.items()}, 10),
        )
        for dim in dims
        for model, ids in rankings.items()
    ]


def agreement_card(first, second, card, runs):
    """Su CSV indipendenti. Il secondo può contenere un sottoinsieme predefinito delle righe."""
    runs = list(runs)
    left = read_card(first, card, runs)
    right = read_card(second, card, runs, subset=True)
    if not right:
        raise ValueError("Nessuna seconda annotazione")
    out = []
    for field in [r.id for r in card.requirements if not r.alternatives] + ["R.G"]:
        gaps = [
            abs(left[i][field] - right[i][field])
            for i in right
            if left[i][field] is not None and right[i][field] is not None
        ]
        out.append(
            {
                "intent_id": card.intent_id,
                "criterion": field,
                "n_pairs": len(gaps),
                "n_unknown": len(right) - len(gaps),
                "exact_agreement": gaps.count(0) / len(gaps) if gaps else None,
                "mean_absolute_gap": sum(gaps) / len(gaps) if gaps else None,
                **{f"gap_{i}": gaps.count(i) for i in range(3)},
            }
        )
    return out
