"""Run the CICLe SmolLM2 plan against a local llama-server; resume from JSONL."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
from cicle import SEED, parse_answer
from data import TARGETS, official
from evaluate import result_for, save_run

cli = ArgumentParser(description=__doc__)
cli.add_argument("--model", default="smollm2-135m")
cli.add_argument("--port", type=int, default=14877)
cli.add_argument("--threads", type=int, default=12)
cli.add_argument("--limit", type=int)
cli.add_argument("--output", type=Path, default=root / "output" / "cicle_smollm2_reproduced.json")
opt = cli.parse_args()
plan = json.loads((here / "plan.json").read_bytes())
rows = plan["llm_log"]
if opt.limit:
    groups = list({r["id"]: None for r in rows})[:opt.limit]
    rows = [r for r in rows if r["id"] in groups]

def infer(row):
    body = {"model": opt.model, "messages": [{"role": "user", "content": row["prompt"]}],
            "stream": False, "temperature": 0, "seed": SEED, "max_tokens": 32, "cache_prompt": True}
    req = Request(f"http://127.0.0.1:{opt.port}/v1/chat/completions",
                  data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=180) as response:
                data = json.load(response)
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str):
                raise ValueError(f"Unexpected reply type '{type(reply)}'")
            return reply, data["usage"]
        except (OSError, ValueError, KeyError, TypeError):
            if attempt == 2:
                raise
            time.sleep(attempt+1)

cache_path = here / (opt.model + ".replies.jsonl")
seen = {}
if cache_path.exists():
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        res = json.loads(line)
        seen[res["id"], res["target"]] = res
todo = [r for r in rows if (r["id"], r["target"]) not in seen]
t0 = time.monotonic()
print(f"{opt.model}: {len(todo)} requests pending; {len(rows)} expected total.", flush=True)
with ThreadPoolExecutor(opt.threads) as pool, cache_path.open("a", encoding="utf-8", buffering=1) as file:
    futures = {pool.submit(infer, r): r for r in todo}
    for completed, future in enumerate(as_completed(futures), start=1):
        row = futures[future]
        reply, usage = future.result()
        record = {"id": row["id"], "target": row["target"], "reply": reply, "usage": usage}
        seen[row["id"], row["target"]] = record
        print(json.dumps(record, ensure_ascii=False), file=file)
        if completed in (12, 24) or completed % 100 == 0:
            dt = time.monotonic() - t0
            print(f"{completed}/{len(todo)} completed; {dt:.1f} s, {completed/dt:.2f} req/s", flush=True)

if opt.limit:
    print(f"Checked {len(rows)} LLM calls across {opt.limit} test examples, no full-test scoring.")
    sys.exit()

assert opt.model == "smollm2-135m", "Record the provenance before exporting a different model."
truth = official("test")
prediction_by_id = {r["id"]: r for r in plan["results"]["test"]["predictions"]}
logs = []
counts = {target: Counter() for target in TARGETS}
tokens = Counter()
for row in rows:
    record = seen[row["id"], row["target"]]
    reply = record["reply"]
    answer = parse_answer(reply, row["candidates"])
    fallback = row["prediction"]
    prediction = answer or fallback
    prediction_by_id[row["id"]][row["target"]] = prediction
    counts[row["target"]]["llm_calls"] += 1
    counts[row["target"]]["invalid_reply_fallback"] += int(answer is None)
    counts[row["target"]]["changed_first_candidate"] += int(prediction != fallback)
    usage = record["usage"]
    tokens.update({key: value for key, value in usage.items() if isinstance(value, int)})
    tokens["cached_prompt_tokens"] += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    logs.append({**row, "reply": reply, "first_candidate_prediction": fallback,
                 "prediction": prediction, "used_fallback": answer is None})

predictions = {target: [prediction_by_id[i][target] for i in truth["id"]] for target in TARGETS}
settings = {**plan["settings"], "backend": "llama.cpp CPU (build b13026)",
            "checkpoint": "bartowski/SmolLM2-135M-Instruct-GGUF",
            "model_author": "HuggingFaceTB", "model": "SmolLM2-135M-Instruct",
            "revision": "09816acd5d99df7be770d85ea30822623dab342c", "quantization": "Q4_K_M",
            "temperature": 0, "max_new_tokens": 32, "server_parallel_slots": 12,
            "server_cpu_threads": 9, "context_tokens_per_slot": 2816,
            "model_file_sha256": (here/"smol.sha256").read_text().split()[0],
            "candidate_only": False, "smoke": False, "test_rows": len(truth)}
assert len(truth) == 997 and len(logs) == 3988
diagnostics = {"test": {k: {**v, **counts[k]}
                        for k, v in plan["diagnostics"]["test"].items()}}
out = opt.output
save_run("cicle", Namespace(output=out, input=None, split="test"), settings,
         {"test": result_for(truth, predictions)}, diagnostics=diagnostics,
         token_usage=dict(tokens), llm_log=logs)
