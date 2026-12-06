"""Shared SemEval score and JSON output for all models."""
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from data import OUTPUT, SOURCE_REVISION, TARGETS, TASKS, fingerprint

PAPER = "https://aclanthology.org/2025.semeval-1.325.pdf"
PUBLISHED_TEST = {
    "tfidf_lr": {"ST1": 0.498, "ST2": 0.183},
    "bert": {"ST1": 0.667, "ST2": 0.165},
}
NOTEBOOK_DEV = {
    "tfidf_lr": {"ST1": 0.449, "ST2": 0.121},
    "bert": {"ST1": 0.591, "ST2": 0.112},
}


## Score hazard on every row; score product only where hazard is right
def semeval_score(hazard_true, product_true, hazard_pred, product_pred):
    ht, pt, hp, pp = map(np.asarray, (hazard_true, product_true, hazard_pred, product_pred))
    if not (len(ht) == len(pt) == len(hp) == len(pp) > 0):
        raise ValueError("Expected equally sized nonempty label arrays")
    correct = hp == ht
    hazard_f1 = f1_score(ht, hp, average="macro", zero_division=0)
    product_f1 = (f1_score(pt[correct], pp[correct], average="macro", zero_division=0)
                  if correct.any() else 0.0)
    return {
        "score": float((hazard_f1 + product_f1) / 2),
        "hazard_macro_f1": float(hazard_f1),
        "product_macro_f1_given_correct_hazard": float(product_f1),
        "correct_hazard_rows": int(correct.sum()),
    }


def scores(frame, predictions):
    result = {}
    for task, (hazard, product) in TASKS.items():
        if not {hazard, product}.issubset(predictions) or not {hazard, product}.issubset(frame):
            continue
        if frame[[hazard, product]].apply(lambda col: col.str.strip().eq("")).any().any():
            continue
        result[task] = semeval_score(frame[hazard], frame[product],
                                     predictions[hazard], predictions[product])
    return result


## Keep row-level predictions, scores, and reproducibility details together
def result_for(frame, predictions):
    if any(len(values) != len(frame) for values in predictions.values()):
        raise ValueError("Every prediction column must have one result per input row")
    rows = [{"id": row_id, **{label: str(values[i]) for label, values in predictions.items()}}
            for i, row_id in enumerate(frame["id"])]
    per_label = {}
    for label in TARGETS:
        if label not in predictions or label not in frame or frame[label].str.strip().eq("").any():
            continue
        truth, pred = frame[label], predictions[label]
        report = classification_report(truth, pred, output_dict=True, zero_division=0)
        per_label[label] = {
            "accuracy": float(accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
            "classes": {key: value for key, value in report.items()
                        if key not in {"accuracy", "macro avg", "weighted avg", "micro avg"}},
        }
    return {"rows": len(rows), "scores": scores(frame, predictions),
            "per_target": per_label, "predictions": rows}


def save_run(model, args, settings, results, **extra):
    environment = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "transformers"):
        try:
            environment[name] = version(name)
        except PackageNotFoundError:
            pass
    if args.input:
        settings = {**settings, "input_sha256": fingerprint(args.input), "input": args.input.name}
    for split, result in results.items():
        reference = (PUBLISHED_TEST if split == "test" else NOTEBOOK_DEV
                     if split == "notebook-dev" else {}).get(model, {})
        if reference and not settings.get("smoke"):
            result["reference"] = {
                task: {"score": value,
                       "delta": round(result["scores"][task]["score"] - value, 6)}
                for task, value in reference.items() if task in result["scores"]
            }
            result["reference_source"] = (
                PAPER + " (Tables 2–3)" if split == "test"
                else "Organizers' notebook output; rounded to three decimal places"
            )
        print(f"{model} / {split}: {len(result['predictions'])} predictions", flush=True)
        for task, values in result["scores"].items():
            print(f"  {task}: {values['score']:.4f}", flush=True)

    target = args.output or OUTPUT / f"{model}_{'external' if args.input else args.split}.json"
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "dataset_revision": SOURCE_REVISION, "settings": settings,
               "environment": environment, "results": results, **extra}
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                      encoding="utf-8")
    print(target)
