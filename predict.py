"""Evaluate CompactNet on its saved split or export Kaggle predictions."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from cifar_data import CLASSES, dataset_id, normalize, read_image, read_training, split_indices
from fast_model import CompactNet, scores

TEST_SIZE = 300000


class TestImages(Dataset):
    def __init__(self, root, count=TEST_SIZE):
        self.directory = root / "test"
        self.count = count
        # Numeric ID order matters. A lexical sort would put 10.png before 2.png.
        ids = {f.name for f in self.directory.iterdir() if f.suffix.lower() == ".png"}
        if len(ids) != count or any(f"{i}.png" not in ids for i in range(1, count + 1)):
            raise ValueError(f"Expected exactly 1.png through {count}.png in {self.directory}")
        template = root / "sampleSubmission.csv"
        if template.exists():
            with template.open(encoding="utf-8-sig", newline="") as f:
                rows = csv.DictReader(f)
                if (rows.fieldnames != ["id", "label"] or
                        [int(r["id"]) for r in rows] != list(range(1, count + 1))):
                    raise ValueError("Unexpected sampleSubmission.csv columns or ID order")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return read_image(self.directory / f"{index + 1}.png")


def load_models(paths, device):
    models, configs = [], []
    for path in paths:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(obj["classes"]) != CLASSES or obj["config"]["model"] != "CompactNet":
            raise ValueError(f"Wrong architecture or class order: {path}")
        net = CompactNet()
        net.load_state_dict(obj["state"])
        models.append(net.to(device, memory_format=torch.channels_last).eval())
        configs.append(obj["config"])
    return models, configs


def check_split(configs, fingerprint):
    seed = configs[0]["split_seed"]
    for cfg in configs:
        if cfg["full"] or cfg["val_size"] != 5000:
            raise ValueError("Full-data checkpoints have no held-out split")
        if cfg["split_seed"] != seed or cfg["dataset_id"] != fingerprint:
            raise ValueError("Dataset content, ordering or split seeds differ")
    return seed


@torch.inference_mode()
def ensemble(models, batch, device, tta):
    x = normalize(batch, device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        logits = sum(scores(net, x, tta != "none") for net in models) / len(models)
        if tta == "shift":
            # Give the unshifted image and the four translations equal total weight.
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            shifted = torch.zeros_like(logits)
            for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last)
                shifted += sum(scores(net, view, True) for net in models)
            logits = (logits + shifted / (4 * len(models))) / 2
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite predictions")
    return logits.argmax(1).cpu()


def validate(args, models, configs, device):
    x, y = read_training(args.data)
    seed = check_split(configs, dataset_id(x, y))
    _, vi = split_indices(y, seed)
    pred = torch.cat([ensemble(models, b, device, args.tta)
                      for b in x[vi].split(args.batch_size)])
    matrix = torch.bincount(y[vi] * 10 + pred, minlength=100).reshape(10, 10)
    correct = int(matrix.trace())
    print(json.dumps({"correct": correct, "n": len(vi), "accuracy": correct / len(vi),
                      "tta": args.tta, "seeds": [c["seed"] for c in configs],
                      "classes": CLASSES, "confusion_matrix": matrix.tolist()}))


def write_submission(output, predictions, count=TEST_SIZE):
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, delete=False)
    tmp = Path(handle.name)
    try:
        with handle as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "label"])
            written = 0
            for batch in predictions:
                for label in batch.tolist():
                    if not 0 <= label < len(CLASSES):
                        raise ValueError("Invalid class index")
                    written += 1
                    writer.writerow([written, CLASSES[label]])
            if written != count:
                raise ValueError(f"Expected {count} predictions, got {written}")
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tta", choices=("none", "flip", "shift"), default="flip")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--output", type=Path, help="Destination for the Kaggle CSV")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Expected --batch-size >= 1 and --workers >= 0")
    device = torch.device(args.device)
    models, configs = load_models(args.checkpoints, device)
    if args.validate:
        validate(args, models, configs, device)
        return
    if args.output.exists():
        raise FileExistsError(f"Choose a new output path: {args.output}")
    dataset = TestImages(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")

    def predictions():
        for i, batch in enumerate(loader):
            yield ensemble(models, batch, device, args.tta)
            if (i + 1) % 50 == 0:
                print(f"Predicted {(i + 1) * args.batch_size}/{len(dataset)}", flush=True)

    write_submission(args.output, predictions())
    print(f"Wrote {len(dataset)} predictions to {args.output}")


if __name__ == "__main__":
    main()
