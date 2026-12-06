"""Reproduce the organizers' character TF-IDF + logistic regression notebook."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from data import TARGETS, parser, run_frames, texts
from evaluate import result_for, save_run

TFIDF = dict(strip_accents="unicode", analyzer="char", ngram_range=(2, 5),
             max_df=0.5, min_df=5)


## Same multinomial objective, with less optimizer history for wide heads.
def low_memory_predict(x, labels, features, history):
    classes, y = np.unique(labels, return_inverse=True)
    n_rows, n_features = x.shape
    n_classes = len(classes)
    transposed = x.T.tocsr()
    indices = np.arange(n_rows)

    def loss_and_gradient(flat):
        weights = flat.reshape(n_features + 1, n_classes)
        probabilities = x @ weights[:-1] + weights[-1]
        normalizers = logsumexp(probabilities, axis=1)
        loss = np.sum(normalizers - probabilities[indices, y])
        loss += 0.5 * np.vdot(weights[:-1], weights[:-1])
        probabilities -= normalizers[:, None]
        np.exp(probabilities, out=probabilities)
        probabilities[indices, y] -= 1
        gradient = np.empty_like(weights)
        gradient[:-1] = transposed @ probabilities
        gradient[:-1] += weights[:-1]
        gradient[-1] = probabilities.sum(axis=0)
        return loss / n_rows, gradient.ravel() / n_rows

    fitted = minimize(loss_and_gradient, np.zeros((n_features + 1) * n_classes),
                      method="L-BFGS-B", jac=True,
                      options={"maxcor": history, "maxiter": 1000, "maxls": 50,
                               "gtol": 1e-4, "ftol": 64 * np.finfo(float).eps})
    if not fitted.success:
        raise RuntimeError(f"Logistic regression did not converge: {fitted.message}")
    weights = fitted.x.reshape(n_features + 1, n_classes)
    print(f"  Low-memory L-BFGS: {fitted.nit} iterations", flush=True)
    return {name: classes[np.argmax(matrix @ weights[:-1] + weights[-1], axis=1)]
            for name, matrix in features.items()}


def main():
    cli = parser(__doc__)
    cli.add_argument("--full-history", action="store_true", help="Use scikit-learn defaults for all heads (requires more RAM)")
    args = cli.parse_args()
    train, evaluation = run_frames(args)

    ## Build one vocabulary using only the training titles
    vectorizer = TfidfVectorizer(**TFIDF)
    x_train = vectorizer.fit_transform(texts(train))
    features = {split: vectorizer.transform(texts(frame)) for split, frame in evaluation.items()}

    ## Fit a separate classifier for each of the four targets
    predictions = {split: {} for split in evaluation}
    optimizers = {}
    for target in TARGETS:
        print(f"Training {target}: {train[target].nunique()} classes", flush=True)
        with threadpool_limits(limits=2, user_api="blas"):
            if not args.full_history and x_train.shape[1] * train[target].nunique() > 5_000_000:
                output = low_memory_predict(x_train, train[target], features, history=2)
                optimizers[target] = "scipy L-BFGS-B (maxcor=2)"
            else:
                model = LogisticRegression(max_iter=1000).fit(x_train, train[target])
                output = {split: model.predict(matrix) for split, matrix in features.items()}
                optimizers[target] = "scikit-learn L-BFGS (default history)"
        for split, values in output.items():
            predictions[split][target] = values

    ## Evaluate both subtasks with the same scorer
    save_run("tfidf_lr", args,
             {"input_fields": ["title"], "train_rows": len(train), "tfidf": TFIDF,
              "logistic_regression": {"max_iter": 1000, "C": 1.0, "class_weight": None,
                                      "optimizer_by_target": optimizers}},
             {split: result_for(frame, predictions[split]) for split, frame in evaluation.items()})


if __name__ == "__main__":
    main()
