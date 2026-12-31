"""Interfaccia da terminale. Nessuna chiamata a pagamento senza --live."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from . import load_config, load_run, runs, session
from .experiments import Job, ablation_plan, campaign, k0_job, read_cards
from .metrics import paired_de, process, rates
from .pooling import export_card, score_card


def display(run):
    s = run.state
    print(f"{run.run_id} | {run.flow} | {s.workflow_status} | {s.final_status or '…'}")
    print(" → ".join(f"{d.actor}.{d.action}" for d in s.decisions))
    print("Budget", s.budget.model_dump(), "Arresto", s.termination_reason)
    if run.question:
        print(run.question)
    if run.error:
        print(run.error)
    if s.final_answer:
        print(s.final_answer.answer)
        print(run.rankings)


def read_k0(path, split, study):
    result = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            if data.get("split", split) != split:
                raise ValueError(f"Split incompatibile per {data['scenario_id']}")
            result.append(
                k0_job(
                    data["scenario_id"],
                    data["text"],
                    source_ids=data.get("source_ids", []),
                    study=study,
                    split=split,
                    participant_id=data.get("participant_id"),
                    category=data.get("category", ""),
                )
            )
    return result


def analytics(args):
    collection = list(runs(args.directory))
    if not collection:
        raise ValueError("Nessuna esecuzione")
    if len({r.fingerprint for r in collection}) != 1:
        raise ValueError("Non mescolare configurazioni diverse")
    cards = read_cards(args.cards) if args.cards else []
    output = Path(args.out)
    if cards:
        plan = Path(args.directory) / "plan" / "manifest.json"
        if plan.exists():
            manifest = json.loads(plan.read_text(encoding="utf-8"))
            if manifest["cards"] != [c.model_dump(mode="json") for c in cards]:
                raise ValueError("Le schede differiscono dal piano congelato")
            planned = {j.run_id: j for j in map(Job.model_validate, manifest["jobs"])}
            if (
                set(planned) != {r.run_id for r in collection}
                or manifest["fingerprint"] != collection[0].fingerprint
                or any(
                    planned[r.run_id].case != r.case or planned[r.run_id].flow != r.flow
                    for r in collection
                )
            ):
                raise ValueError("Campagna incompleta oppure configurazione incompatibile")
        if any(r.state.workflow_status not in ("COMPLETED", "FAILED") for r in collection):
            raise ValueError("Completare le sessioni sospese prima del pooling")
    if args.cmd == "pool":
        output.mkdir(parents=True, exist_ok=True)
        for i, card in enumerate(cards, 1):
            export_card(output / f"intent_{i:03}.csv", card, collection)
        return
    if args.cmd == "score":
        records = [
            row
            for i, card in enumerate(cards, 1)
            for row in score_card(Path(args.labels) / f"intent_{i:03}.csv", card, collection)
        ]
        if len(records) != len(collection):
            raise ValueError("Copertura delle schede incompleta")
    else:
        records = [process(r) for r in collection]
    frame = pd.DataFrame(records)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.jsonl").open("x", encoding="utf-8") as stream:
        frame.to_json(stream, orient="records", lines=True, force_ascii=False)
    frame.to_csv(output / "runs.csv", index=False, mode="x")
    rates(frame).to_csv(output / "rates.csv", index=False, mode="x")
    if args.cmd == "score" and set(frame.flow) >= {"D", "E"}:
        for metric in (
            "full_coverage",
            "communicated_coverage",
            "full_item_cvr",
            "communicated_item_cvr",
            "full_item_requirement_violation_rate",
            "communicated_item_requirement_violation_rate",
            "communicated_list_cvr",
            "communicated_semantic",
            "information_acquisition",
            "total_tokens",
            "mcp_calls",
            "clarifications",
            "fill_rate",
            *[c for c in frame.columns if c.startswith(("ndcg@", "precision@"))],
            "full_list_cvr",
            "full_semantic",
            "mean_global",
            "llm_calls",
            "processing_ms",
        ):
            if metric in frame:
                paired_de(frame, metric).to_csv(
                    output / f"paired_{metric}.csv", index=False, mode="x"
                )


async def execute(args):
    if args.cmd == "prompt":
        agent = load_config(args.config).roles[args.role]
        print(agent.profile.model_dump_json(indent=2), agent.system_prompt, sep="\n")
        return
    if args.cmd == "show":
        run = load_run(args.directory, args.run_id)
        display(run)
        if args.raw:
            print(run.model_dump_json(indent=2))
        return
    if args.cmd in ("pool", "score", "summary"):
        analytics(args)
        return
    print("LIVE · provider configurati e MCP" if args.live else "DEMO · dati e agenti simulati")
    failed = False
    async with session(live=args.live, config_path=args.config, directory=args.directory) as app:
        if args.cmd == "run":
            run = await app.start(args.text, args.flow)
            display(run)
            failed = bool(run.error)
        elif args.cmd == "reply":
            run = await app.reply(args.run_id, args.text, disclosed=args.ids)
            display(run)
            failed = bool(run.error)
        else:
            cards = []
            if args.cmd == "ablation":
                cards = read_cards(args.cards)
                jobs = ablation_plan(cards, args.split)
            else:
                jobs = read_k0(args.input, args.split, args.study)

            async def operator(job, run):
                card = next(c for c in cards if c.intent_id == job.case.intent_id)
                print("Scheda privata operatore", card.full)
                print(
                    {r.id: r.description for r in card.requirements},
                    "Già detti",
                    sorted(run.communicated),
                )
                print(run.question)
                answer = input("Risposta utente > ")
                ids = input("ID comunicati separati da spazi (invio se nessuno) > ").split()
                return answer, ids

            async for run in campaign(
                app,
                jobs,
                cards=cards,
                max_new=args.max_new,
                operator=operator if args.interactive else None,
            ):
                display(run)
                if run.error:
                    failed = True
                    if not args.continue_after_error:
                        break
    if failed:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/orchestration_v2.json")
    parser.add_argument("--directory", help="Cartella snapshot, una per campagna")
    parser.add_argument("--live", action="store_true", help="Abilita chiamate LLM reali")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompt")
    p.add_argument("role", choices=["elicitation", "validator", "orchestrator", "answer"])
    p = sub.add_parser("run")
    p.add_argument("flow", choices=list("ABCDE"))
    p.add_argument("text")
    p = sub.add_parser("reply")
    p.add_argument("run_id")
    p.add_argument("text")
    p.add_argument("--ids", nargs="*", default=[])
    p = sub.add_parser("show")
    p.add_argument("run_id")
    p.add_argument("--raw", action="store_true")
    for mode in ["k0", "ablation"]:
        p = sub.add_parser(mode)
        p.add_argument("--split", choices=["pilot", "validation", "test"], default="pilot")
        p.add_argument("--max-new", type=int)
        p.add_argument("--continue-after-error", action="store_true")
        p.set_defaults(interactive=False)
        if mode == "ablation":
            p.add_argument("cards")
            p.add_argument("--interactive", action="store_true")
        else:
            p.add_argument(
                "input", help="JSONL con scenario_id, text e source_ids per richieste ricostruite"
            )
            p.add_argument("--study", choices=["1A", "1B", "1C"], required=True)
    for mode in ["pool", "score", "summary"]:
        p = sub.add_parser(mode)
        p.set_defaults(cards=None)
        if mode != "summary":
            p.add_argument("cards")
        if mode == "score":
            p.add_argument("labels")
        p.add_argument("out")
    args = parser.parse_args()
    if args.directory is None:
        if args.cmd in ("k0", "ablation", "pool", "score", "summary"):
            parser.error("Specificare --directory prima del comando per isolare la campagna")
        args.directory = "outputs/ae_live" if args.live else "outputs/ae_demo"
    asyncio.run(execute(args))


if __name__ == "__main__":
    main()
