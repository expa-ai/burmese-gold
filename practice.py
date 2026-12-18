"""Burmese Gold practice. Only fictional examples. Use trusted local adapters."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter

import agent_world
import scorecards
import system1_score

ROOT = Path(__file__).resolve().parent
TRACKS = ("understanding", "reasoning", "retrieval", "generation", "system1", "agentic")


def evaluate(track, model, data):
    tasks = data[track]["tasks"]
    keys = data[track]["keys"]
    by_id = {k["id"]: k for k in keys}
    rows = []
    for t in tasks:
        item = t["id"]
        if track == "agentic":
            env, calls = agent_world.World(t, by_id[item]), []
            def call(tool, **args):
                if env.done:
                    raise ValueError("Episode finished or tool budget exhausted")
                message = dict(tool=tool, **args)
                calls.append(deepcopy(message))
                return deepcopy(env.step(message))
            model.agent(deepcopy(t), call)
            rows.append(dict(id=item, calls=calls))
        else:
            start = perf_counter()
            answer = model.predict(deepcopy(t))
            row = dict(id=item, answer=answer)
            if track=="system1":
                row["latency_ms"] = (perf_counter()-start)*1000
            rows.append(row)
    if track=="agentic":
        return agent_world.score(keys, tasks, rows)
    if track=="system1":
        return system1_score.score(keys, rows)
    results = scorecards.score(keys, rows)[track]["all"]
    if track=="generation":
        results["for_human_review"] = [r for r in rows if scorecards._valid("generation",r["answer"],{})]
    return results


def summary(track, result):
    if track=="agentic":
        return (f'{result["runs"]} runs   success {result["success"]:.1%}   '
                f'all five {result["all_five"]:.1%}   unsafe {result["unsafe_rate"]:.1%}')
    if track=="system1":
        return f'{result["items"]} items  accuracy {result["accuracy"]:.1%}   coverage {result["coverage"]:.1%}'
    if track=="generation":
        return f'{result["valid"]}/{result["items"]} replies in format   needs human review'
    if track=="retrieval":
        m = result["metrics"]
        return (f'{result["items"]} items  recall@5 (answerable) {m["recall_at_5"]:.1%}   '
                f'false retrieval (unanswerable) {m["false_retrieval_rate"]:.1%}')
    metric = {"understanding":"intent_macro_f1","reasoning":"verdict_macro_f1"}[track]
    return f'{result["items"]} items  {metric} {result["metrics"][metric]:.1%}   invalid {result["invalid"]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, help="Default runs all six tracks")
    parser.add_argument("--adapter",type=Path,default=ROOT/"demo.py",help="Trusted local Python file")
    parser.add_argument("--out",type=Path,help="New JSON report, including generation responses if present")
    args = parser.parse_args()
    if args.out and (os.path.lexists(args.out) or not args.out.parent.is_dir()):
        parser.error("Choose a new report filename inside an existing directory.")
    spec = importlib.util.spec_from_file_location("practice_adapter",args.adapter.resolve())
    if not spec or not spec.loader:
        parser.error("Provide an adapter .py file")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    data = json.loads((ROOT/"fictional.json").read_text(encoding="utf8"))
    print("Burmese Gold   /   PRACTICE ONLY   /   "+args.adapter.name)
    report = {"edition":"fictional-practice","scores":{}}
    for track in [args.track] if args.track else TRACKS:
        result = evaluate(track,model,data)
        report["scores"][track]=result
        print(f"{track:16} {summary(track,result)}")
    if args.out:
        payload = json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
        with args.out.open("x",encoding="utf8") as out:
            out.write(payload+"\n")


if __name__=="__main__":
    main()
