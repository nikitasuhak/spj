"""Fine-tune BERT-base-uncased for each of the four Task 9 labels."""
from pathlib import Path
import random

import numpy as np
from sklearn.preprocessing import LabelEncoder

from data import OUTPUT, TARGETS, parser, run_frames, texts
from evaluate import result_for, save_run

CHECKPOINT = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEED = 2024


def main():
    cli = parser(__doc__)
    cli.add_argument("--checkpoint", default=CHECKPOINT, help="HF model ID or local directory")
    cli.add_argument("--epochs", default=3, type=int)
    cli.add_argument("--batch-size", default=8, type=int)
    cli.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    cli.add_argument("--smoke", action="store_true", help="One training batch and two predictions")
    args = cli.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        cli.error("--epochs and --batch-size must be positive")
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, BertForSequenceClassification,
                              get_linear_schedule_with_warmup)

    ## Fix the run seed and prepare the title text
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable in this PyTorch installation")
    train, evaluation = run_frames(args)
    if args.smoke:
        train = train.sample(n=min(8, args.batch_size), random_state=SEED)
        evaluation = {split: frame.iloc[:2] for split, frame in evaluation.items()}
        if args.output is None:
            args.output = OUTPUT / "bert_smoke.json"

    source = {"revision": REVISION} if args.checkpoint == CHECKPOINT else {}
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, **source)

    def batches(frame, targets=None):
        def collate(rows):
            batch = tokenizer([title for title, _ in rows], truncation=True, max_length=512,
                              padding=True, return_tensors="pt")
            if targets is not None:
                batch["labels"] = torch.tensor([label for _, label in rows])
            return batch
        rows = list(zip(texts(frame), [0] * len(frame) if targets is None else targets))
        return DataLoader(rows, batch_size=args.batch_size, shuffle=targets is not None,
                          generator=torch.Generator().manual_seed(SEED), collate_fn=collate)

    ## Train and predict one independent head at a time
    predictions = {split: {} for split in evaluation}
    epochs = 1 if args.smoke else args.epochs
    for target in TARGETS:
        encoder = LabelEncoder()
        y = encoder.fit_transform(train[target])
        print(f"Training {target}: {len(encoder.classes_)} classes on {device}", flush=True)
        if len(encoder.classes_) < 2:
            for split, frame in evaluation.items():
                predictions[split][target] = [encoder.classes_[0]] * len(frame)
            continue
        model = BertForSequenceClassification.from_pretrained(
            args.checkpoint, num_labels=len(encoder.classes_), **source).to(device)
        training = batches(train, y)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, eps=1e-6, weight_decay=0.0)
        schedule = get_linear_schedule_with_warmup(optimizer, 0, len(training) * epochs)
        model.train()
        for epoch in range(epochs):
            for batch in training:
                optimizer.zero_grad(set_to_none=True)
                loss = model(**{name: value.to(device) for name, value in batch.items()}).loss
                loss.backward()
                optimizer.step()
                schedule.step()
            print(f"  epoch {epoch + 1}/{epochs}, last loss {loss.item():.4f}", flush=True)

        model.eval()
        with torch.inference_mode():
            for split, frame in evaluation.items():
                ids = []
                for batch in batches(frame):
                    logits = model(**{name: value.to(device) for name, value in batch.items()}).logits
                    ids.extend(logits.argmax(dim=1).cpu().tolist())
                predictions[split][target] = encoder.inverse_transform(ids)
        del model, optimizer, schedule

    ## Keep smoke results separate from the benchmark
    save_run("bert", args,
             {"input_fields": ["title"], "train_rows": len(train), "checkpoint": args.checkpoint,
              "revision": source.get("revision"), "local_checkpoint": Path(args.checkpoint).is_dir(),
              "seed": SEED, "device": device, "batch_size": args.batch_size, "epochs": epochs,
              "learning_rate": 5e-5, "adamw_eps": 1e-6, "weight_decay": 0.0, "max_tokens": 512, "smoke": args.smoke},
             {split: result_for(frame, predictions[split]) for split, frame in evaluation.items()})


if __name__ == "__main__":
    main()
