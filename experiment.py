"""Compare input text and coarse-to-fine reranking on the official validation split."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from threadpoolctl import threadpool_limits

from data import OUTPUT, TARGETS, official, read_csv, texts
from evaluate import result_for, save_run, scores

FEATURE_MODES = ("title", "title-text")
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)
PAIRS = (("hazard-category", "hazard"), ("product-category", "product"))
SEED = 2024


## Learn how often each fine label belongs to each coarse class.
def parent_map(train, coarse, fine, classifiers):
    coarse_ids = {label: i for i, label in enumerate(classifiers[coarse].classes_)}
    fine_ids = {label: i for i, label in enumerate(classifiers[fine].classes_)}
    mapping = np.zeros((len(coarse_ids), len(fine_ids)))
    for (parent, child), count in train.groupby([coarse, fine]).size().items():
        mapping[coarse_ids[parent], fine_ids[child]] = count
    return mapping / mapping.sum(axis=0)


## Keep the coarse predictions; rerank the fine labels with coarse probabilities.
def decode(probabilities, classifiers, maps, weight):
    predictions = {label: classifiers[label].classes_[values.argmax(axis=1)]
                   for label, values in probabilities.items()}
    if weight:
        for coarse, fine in PAIRS:
            support = probabilities[coarse] @ maps[fine]
            rank = np.log(np.maximum(probabilities[fine], 1e-12))
            rank += weight * np.log(np.maximum(support, 1e-12))
            predictions[fine] = classifiers[fine].classes_[rank.argmax(axis=1)]
    return predictions


def consistency(predictions, classifiers, maps):
    rates = {}
    for coarse, fine in PAIRS:
        coarse_ids = np.searchsorted(classifiers[coarse].classes_, predictions[coarse])
        fine_ids = np.searchsorted(classifiers[fine].classes_, predictions[fine])
        rates[fine] = float((maps[fine][coarse_ids, fine_ids] > 0).mean())
    return rates


def probabilities(frame, mode, vectorizer, classifiers):
    x = vectorizer.transform(texts(frame, mode))
    return {label: model.predict_proba(x) for label, model in classifiers.items()}


def main():
    cli = ArgumentParser(description=__doc__)
    evaluation = cli.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate-test", action="store_true", help="Score the validation winner on test")
    evaluation.add_argument("--input", type=Path, help="Predict an external CSV after selection on validation")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    args.split = "validation"
    if args.output is None:
        suffix = "test" if args.evaluate_test else ("external" if args.input else "valid")
        args.output = OUTPUT / f"experiment_{suffix}.json"
    train, valid = official("train"), official("valid")

    ## Reuse one model fit per representation across all hierarchy weights.
    fitted, trials = {}, []
    vectorizer_settings = dict(ngram_range=(1, 2), min_df=2, max_features=80_000,
                               sublinear_tf=True)
    classifier_settings = dict(loss="log_loss", random_state=SEED, max_iter=1000,
                               tol=1e-3, alpha=1e-4, n_jobs=2)
    for mode in FEATURE_MODES:
        vectorizer = TfidfVectorizer(**vectorizer_settings, dtype=np.float32)
        x = vectorizer.fit_transform(texts(train, mode))
        print(f"{mode}: {x.shape[1]} features", flush=True)
        classifiers = {}
        for label in TARGETS:
            print(f"  training {label}", flush=True)
            with threadpool_limits(limits=1):
                classifiers[label] = SGDClassifier(**classifier_settings).fit(x, train[label])
        maps = {fine: parent_map(train, coarse, fine, classifiers) for coarse, fine in PAIRS}
        fitted[mode] = vectorizer, classifiers, maps
        estimates = probabilities(valid, mode, vectorizer, classifiers)
        for weight in WEIGHTS:
            predictions = decode(estimates, classifiers, maps, weight)
            scored = scores(valid, predictions)
            compatible = consistency(predictions, classifiers, maps)
            mean = (scored["ST1"]["score"] + scored["ST2"]["score"]) / 2
            trials.append({"input": mode, "weight": weight, "selection_mean": mean,
                           "scores": scored, "compatibility_with_ST1": compatible})
            print(f"  weight={weight}: ST1={scored['ST1']['score']:.4f}, "
                  f"ST2={scored['ST2']['score']:.4f}", flush=True)

    ## Freeze the winner on validation before loading the test labels.
    winner = max(trials, key=lambda row: row["selection_mean"])
    mode, weight = winner["input"], winner["weight"]
    vectorizer, classifiers, maps = fitted[mode]
    splits = {"valid": valid}
    if args.evaluate_test:
        splits["test"] = official("test")
    if args.input:
        splits["external"] = read_csv(args.input)
    results = {}
    for split, frame in splits.items():
        prediction = decode(probabilities(frame, mode, vectorizer, classifiers),
                            classifiers, maps, weight)
        results[split] = result_for(frame, prediction)
        results[split]["compatibility_with_ST1"] = consistency(prediction, classifiers, maps)
    save_run("experiment", args,
             {"input": mode, "weight": weight, "seed": SEED, "train_rows": len(train),
              "tfidf": vectorizer_settings, "classifier": classifier_settings,
              "selection_metric": "mean of validation ST1 and ST2 (internal only)",
              "ties": "first listed (title before title-text, then lower weight)"},
             results, validation_trials=trials)


if __name__ == "__main__":
    main()
