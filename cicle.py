"""Run CICLe for ST1 and its rare-class adaptation for ST2."""
from collections import Counter
import json
import re
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from data import OUTPUT, TARGETS, TASKS, parser, run_frames, texts
from evaluate import result_for, save_run

LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISIONS = {
    LLAMA: "0e9e39f249a16976918f6564b8830bc894c89659",
    SMOL: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
SEED = 42
ALPHA = 0.05


## Separate classifier examples from calibration examples.
def indices_for(labels, fine):
    ids = np.arange(len(labels))
    if not fine:
        return train_test_split(ids, test_size=0.2, random_state=SEED, stratify=labels)
    rng = np.random.default_rng(SEED)
    fit, calibration = [], []
    for label in np.unique(labels):
        group = rng.permutation(ids[labels == label])
        size = min(len(group) - 1, max(1, round(0.2 * len(group))))
        fit.extend(group[size:])
        calibration.extend(group[:size])
    return np.asarray(fit), np.asarray(calibration)


## Use conservative class-conditional conformal p-values in the ST2 adaptation.
def conformal_fine(model, dev_x, y_calibration, probabilities):
    cal_proba = model.predict_proba(dev_x)
    keep = np.empty_like(probabilities, dtype=bool)
    for col, label in enumerate(model.classes_):
        calibration = np.sort(cal_proba[y_calibration == label, col])
        counts = np.searchsorted(calibration, probabilities[:, col], side="right")
        keep[:, col] = (1 + counts) / (len(calibration) + 1) > ALPHA
    return keep


## Retrieve two near training examples per candidate using cosine similarity.
def select_examples(candidates, by_label, similarity, train_titles):
    examples = []
    for label in candidates:
        rows = by_label[label]
        nearest = rows[np.argsort(-similarity[rows], kind="stable")[:2]]
        examples.extend((train_titles[i], label, similarity[i]) for i in nearest)
    return sorted(examples, key=lambda row: -row[2])


def prompt_for(label, title, examples, candidates, fine):
    task = label.split("-")[0]
    quoted = lambda value: value.replace('"', "'")
    lines = [f"We are looking for food {task}s in texts. "
             "Here are some labeled examples sorted from most probable to least probable:"]
    lines.extend(f'"{quoted(text)}" => {answer}' for text, answer, _ in examples)
    if fine:
        lines.append("Choose one of these labels: " + json.dumps(candidates, ensure_ascii=False))
    lines.extend(("Please predict the correct class for the following sample. Only provide the class label.",
                  f'"{quoted(title)}" => '))
    return "\n\n".join(lines)


def parse_answer(reply, candidates):
    lookup = {name.casefold(): name for name in candidates}
    direct = lookup.get(reply.strip().strip("\"'`").casefold())
    if direct:
        return direct
    quoted = re.findall(r'["`]([^"`\n]+)["`]', reply)
    matched = {lookup[value.strip().casefold()] for value in quoted
               if value.strip().casefold() in lookup}
    return next(iter(matched)) if len(matched) == 1 else None


## Load a chat model only when a prediction needs it.
def generator(args):
    if args.backend == "ollama":
        def generate(prompt):
            request = Request(args.ollama_url.rstrip("/") + "/api/chat", data=json.dumps({
                "model": args.checkpoint, "messages": [{"role": "user", "content": prompt}],
                "stream": False, "options": {"temperature": 0, "seed": SEED, "num_predict": 32},
            }).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                return json.load(response)["message"]["content"]
        return generate
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, revision=args.revision,
                                                dtype=dtype).to(device)
    model.eval()

    def generate(prompt):
        content = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(content, add_generation_prompt=True,
                                               tokenize=True, return_dict=True,
                                               return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
    return generate


def main():
    cli = parser(__doc__)
    cli.add_argument("--backend", choices=("hf", "ollama"), default="hf")
    cli.add_argument("--checkpoint", help="Hugging Face model ID, local folder or Ollama model tag")
    cli.add_argument("--revision", help="Hugging Face commit hash for the chosen checkpoint")
    cli.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    cli.add_argument("--max-fine-candidates", type=int, default=8)
    cli.add_argument("--limit", type=int, help="Predict only N rows per split; for smoke tests")
    cli.add_argument("--candidate-only", action="store_true", help="Diagnostic with no LLM calls")
    cli.add_argument("--log-prompts", action="store_true", help="Keep actual LLM prompts and replies")
    args = cli.parse_args()
    args.checkpoint = args.checkpoint or (LLAMA if args.backend == "hf" else None)
    if args.backend == "hf" and args.revision is None:
        args.revision = REVISIONS.get(args.checkpoint)
    if not args.candidate_only and not args.checkpoint:
        cli.error("--backend ollama requires --checkpoint MODEL_TAG")
    if args.max_fine_candidates < 1 or (args.limit is not None and args.limit < 1):
        cli.error("candidate cap and row limit must be positive")

    from crepes import WrapClassifier
    train, evaluation = run_frames(args)
    if args.limit:
        evaluation = {split: frame.iloc[:args.limit] for split, frame in evaluation.items()}
    if args.output is None and (args.limit or args.candidate_only):
        args.output = OUTPUT / f"cicle_{'candidate_only' if args.candidate_only else 'smoke'}.json"
    train_titles = texts(train)
    vectorizer = TfidfVectorizer()
    x = vectorizer.fit_transform(train_titles)
    inputs = {split: vectorizer.transform(texts(frame)) for split, frame in evaluation.items()}
    predictions = {split: {} for split in evaluation}
    diagnostics = {split: {} for split in evaluation}
    prompt_log, generate = [], None

    for label in TARGETS:
        fine = label in TASKS["ST2"]
        y = train[label].to_numpy()
        fit, cal = indices_for(y, fine)
        print(f"Training {label}: {len(fit)} fit, {len(cal)} calibration", flush=True)
        with threadpool_limits(limits=2, user_api="blas"):
            if fine:
                model = SGDClassifier(loss="log_loss", random_state=SEED, n_jobs=2).fit(x[fit], y[fit])
            else:
                model = LogisticRegression().fit(x[fit], y[fit])
                wrapper = WrapClassifier(model).calibrate(x[cal], y[cal], class_cond=True, seed=SEED)
        by_label = {key: fit[y[fit] == key] for key in model.classes_}
        for split, frame in evaluation.items():
            features = inputs[split]
            probabilities = model.predict_proba(features)
            keep = (conformal_fine(model, x[cal], y[cal], probabilities) if fine else
                    wrapper.predict_set(features.toarray(), confidence=1-ALPHA, seed=SEED).astype(bool))
            output, counts = [], Counter()
            for i, (title, row_id) in enumerate(zip(frame["title"], frame["id"])):
                selected = np.flatnonzero(keep[i])
                selected = selected[np.argsort(-probabilities[i, selected], kind="stable")]
                if fine and len(selected) > args.max_fine_candidates:
                    selected = selected[:args.max_fine_candidates]
                    counts["shortlist_capped"] += 1
                candidates = model.classes_[selected].tolist()
                fallback = candidates[0] if candidates else model.classes_[probabilities[i].argmax()]
                if not candidates or args.candidate_only:
                    counts["empty_set_fallback" if not candidates else "candidate_only"] += 1
                    output.append(fallback)
                    continue
                sim = (x @ features[i].T).toarray().ravel()
                examples = select_examples(candidates, by_label, sim, train_titles)
                if len(examples) < 2:
                    counts["one_example"] += 1
                    output.append(fallback)
                    continue
                if generate is None:
                    generate = generator(args)
                prompt = prompt_for(label, title, examples, candidates, fine)
                reply = generate(prompt)
                answer = parse_answer(reply, candidates)
                counts["llm_calls"] += 1
                if answer is None:
                    counts["invalid_reply_fallback"] += 1
                output.append(answer or fallback)
                if args.log_prompts:
                    prompt_log.append({"split": split, "id": row_id, "target": label, "prompt": prompt,
                                       "reply": reply, "prediction": output[-1], "used_fallback": answer is None})
                if (i + 1) % 50 == 0:
                    print(f"  {split} / {label}: {i+1}/{len(frame)}", flush=True)
            predictions[split][label] = output
            diagnostics[split][label] = dict(counts)

    save_run("cicle", args,
             {"input_fields": ["title"], "train_rows": len(train), "seed": SEED, "alpha": ALPHA,
              "backend": args.backend, "checkpoint": args.checkpoint, "revision": args.revision,
              "st1": "organizers' method with checked LLM replies",
              "st2": "adaptation: SGD, rare-class split, conservative p-values, capped shortlist",
              "fine_candidate_cap": args.max_fine_candidates, "candidate_only": args.candidate_only,
              "smoke": bool(args.limit)},
             {split: result_for(frame, predictions[split]) for split, frame in evaluation.items()},
             diagnostics=diagnostics, **({"llm_log": prompt_log} if args.log_prompts else {}))


if __name__ == "__main__":
    main()
