"""Load the official Task 9 splits, keeping input fields separate from labels."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
OUTPUT = ROOT / "output"
SOURCE_REVISION = "3493f252923f6bebb727fc4086b894e807a83489"
SOURCE = ("https://raw.githubusercontent.com/food-hazard-detection-semeval-2025/"
          "food-hazard-detection-semeval-2025.github.io/" + SOURCE_REVISION + "/data/")
TASKS = {"ST1": ("hazard-category", "product-category"), "ST2": ("hazard", "product")}
TARGETS = tuple(label for pair in TASKS.values() for label in pair)
FEATURES = ("title", "text")
SIZES = {"train": 5082, "valid": 565, "test": 997}
HASHES = {
    "train": "e1309f1d6d68b9047fa096de95403c6998df5af5c976b79d73b219cefddfb81a",
    "valid": "80dc04c1d9b0024d2f31e496b524e0f787c9385b0817c028e02f3370d9b1ab18",
    "test": "3dd8102b0031cd272dbead22efc60a868c985cf32c3ea68379402de9d38c1e77",
}

BLIND_SOURCE = {
    "valid": "26c12bc0-3878-4edf-8b4a-9682763c0b7e",
    "test": "5695a2da-4c2b-4447-8c0c-2a30252f648c",
}
BLIND_HASHES = {
    "valid": "db1de2e1d522d5836634079177bdcf01f6335917ad8ceec1d3727670e2126411",
    "test": "629a0b5fa3a56876853f94d0298995d2aaf34c714085ce90683d3e9188a46134",
}


## Read and validate
def read_csv(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if frame.empty or "title" not in frame:
        raise ValueError(f"{path}: expected a nonempty CSV with a title column")
    if "id" not in frame:
        if "Unnamed: 0" in frame:
            frame = frame.rename(columns={"Unnamed: 0": "id"})
        else:
            frame["id"] = [str(i) for i in range(len(frame))]
    if frame["id"].duplicated().any() or frame["id"].str.strip().eq("").any():
        raise ValueError(f"{path}: empty or duplicate IDs")
    return frame


def path_for(split):
    return DATA / f"incidents_{split}.csv"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def official(split):
    path = path_for(split)
    if fingerprint(path) != HASHES[split]:
        raise ValueError(f"{path}: file differs from official revision {SOURCE_REVISION}")
    frame = read_csv(path)
    if len(frame) != SIZES[split]:
        raise ValueError(f"{path}: expected {SIZES[split]} rows")
    for field in (*FEATURES, *TARGETS):
        if field not in frame or frame[field].str.strip().eq("").any():
            raise ValueError(f"{path}: missing values for {field}")
    return frame


## Select only allowed input fields
def texts(frame, mode="title"):
    if mode == "title":
        return frame["title"].tolist()
    if "text" not in frame:
        raise ValueError("title-text mode requires a text column")
    return (frame["title"] + "\n" + frame["text"]).tolist()


## Share the same run options across the models
def parser(description):
    cli = ArgumentParser(description=description)
    inputs = cli.add_mutually_exclusive_group()
    inputs.add_argument("--split", choices=("valid", "test", "both", "notebook-dev"),
                        default="valid")
    inputs.add_argument("--input", type=Path, help="External CSV with title; labels optional")
    cli.add_argument("--output", type=Path, help="Custom JSON output path")
    return cli


def run_frames(args):
    train = official("train")
    if args.input:
        return train, {"external": read_csv(args.input)}
    if args.split == "notebook-dev":
        train, dev = train_test_split(train, test_size=0.2, random_state=2024)
        return train, {"notebook-dev": dev}
    splits = ("valid", "test") if args.split == "both" else (args.split,)
    return train, {split: official(split) for split in splits}


## Inspect source data without changing the CSVs
def audit():
    frames = {name: official(name) for name in SIZES}
    report = {"revision": SOURCE_REVISION, "license": "CC BY-NC-SA 4.0", "splits": {}}
    train = frames["train"]
    train_titles = set(train["title"].str.strip().str.casefold())
    train_exact = set(zip(train["title"], train["text"]))
    for name, frame in frames.items():
        exact = list(zip(frame["title"], frame["text"]))
        counts = {field: frame[field].value_counts().to_dict() for field in TARGETS}
        report["splits"][name] = {
            "rows": len(frame),
            "ids_also_used_in_train": len(set(frame["id"]) & set(train["id"])) if name != "train" else None,
            "exact_title_text_pairs_also_in_train": len(set(exact) & train_exact) if name != "train" else None,
            "rows_with_exact_title_text_also_in_train": sum(pair in train_exact for pair in exact)
            if name != "train" else None,
            "source": SOURCE + path_for(name).name,
            "sha256": HASHES[name],
            "unique_labels": {field: len(counts[field]) for field in TARGETS},
            "class_counts": counts,
            "test_rows_with_label_unseen_in_train": {
                field: int((~frame[field].isin(train[field])).sum()) for field in TARGETS
            } if name != "train" else {},
            "shared_distinct_titles_with_train": len(
                set(frame["title"].str.strip().str.casefold()) & train_titles
            ) if name != "train" else None,
        }
    report["unlabeled"] = {}
    for split, source_id in BLIND_SOURCE.items():
        path = DATA / f"incidents_{split}_unlabeled.csv"
        blind = read_csv(path)
        matches = blind.equals(frames[split].drop(columns=list(TARGETS)))
        if not matches or fingerprint(path) != BLIND_HASHES[split]:
            raise ValueError(f"{path}: does not match the official blind release")
        report["unlabeled"][split] = {
            "rows": len(blind), "sha256": BLIND_HASHES[split], "matches_labeled_inputs": matches,
            "source": "https://codalab.lisn.upsaclay.fr/my/datasets/download/" + source_id,
        }
    archive_path = DATA / "food_recall_incidents_zenodo.csv"
    archive_hash = "7a9c8007d253283baaa2c04a25d2671d47e6df3cbbd5f88edf49ebeb76280e96"
    if fingerprint(archive_path) != archive_hash:
        raise ValueError(f"{archive_path}: does not match the Zenodo release")
    archive = pd.read_csv(archive_path, usecols=["language", "semeval-split"])
    report["zenodo_reference"] = {
        "source": "https://zenodo.org/records/15007331",
        "sha256": archive_hash, "rows": len(archive),
        "languages": archive["language"].value_counts().to_dict(),
        "archive_split_counts": archive["semeval-split"].value_counts().to_dict(),
        "used_in_experiments": False,
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    print({name: len(frame) for name, frame in frames.items()})


if __name__ == "__main__":
    audit()
