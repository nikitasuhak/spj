"""Prepare official test prompts and candidate labels for CICLe CPU."""
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import cicle

captured = []
parser = cicle.parse_answer
def record_candidates(reply, candidates):
    captured.append(list(candidates))
    return parser(reply, candidates)

cicle.parse_answer = record_candidates
cicle.generator = lambda args: lambda prompt: ""
planpath = Path(__file__).with_name("plan.raw.json")
sys.argv = ["cicle.py", "--backend", "ollama", "--checkpoint", "prompt-preparation-only",
            "--split", "test", "--log-prompts", "--output", str(planpath)]
cicle.main()
plan = json.loads(planpath.read_bytes())
logs = plan["llm_log"]
assert len(logs) == len(captured)
for row, candidates in zip(logs, captured):
    row["candidates"] = candidates
Path(__file__).with_name("plan.json").write_text(json.dumps(plan, ensure_ascii=False))
print("Prepared real prompts:", len(logs), "on", plan["results"]["test"]["rows"], "reports", flush=True)
