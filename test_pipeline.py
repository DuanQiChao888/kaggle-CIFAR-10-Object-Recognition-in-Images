"""Small CPU checks, no downloads or competition data needed."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from cifar_data import CLASSES, dataset_id, split_indices
from fast_model import jitter
from predict import TestImages, check_split, ensemble, load_models, write_submission
from train import train


class PipelineTests(unittest.TestCase):
    def test_stratified_holdout(self):
        y = torch.arange(10).repeat_interleave(5000)
        train_ids, valid = split_indices(y, 2026)
        self.assertEqual(torch.bincount(y[valid]).tolist(), [500] * 10)
        self.assertEqual(torch.bincount(y[train_ids]).tolist(), [4500] * 10)
        self.assertEqual(torch.cat([train_ids, valid]).unique().numel(), 50000)
        self.assertTrue(torch.equal(valid, split_indices(y, 2026)[1]))
        self.assertFalse(torch.equal(valid, split_indices(y, 42)[1]))

    def test_incompatible_validation(self):
        config = dict(full=False, val_size=5000, split_seed=2026, dataset_id="train")
        self.assertEqual(check_split([config], "train"), 2026)
        for change in [dict(full=True), dict(dataset_id="other"), dict(split_seed=42)]:
            with self.assertRaises(ValueError):
                check_split([config, dict(config, **change)], "train")

    def test_numeric_images_and_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test").mkdir()
            for i in range(1, 12):
                Image.new("RGB", (32, 32), (i, 0, 0)).save(root / "test" / f"{i}.png")
            images = TestImages(root, 11)
            self.assertEqual([int(images[i][0, 0, 0]) for i in range(11)], list(range(1, 12)))
            output = root / "submission.csv"
            write_submission(output, [torch.tensor([3, 4]), torch.tensor([1])], 3)
            with output.open(newline="") as f:
                self.assertEqual(list(csv.reader(f)), [["id", "label"], ["1", "cat"],
                                                       ["2", "deer"], ["3", "automobile"]])
            original = output.read_bytes()
            for batch in [torch.tensor([0]), torch.tensor([0, 1, 10])]:
                with self.assertRaises(ValueError):
                    write_submission(output, [batch], 3)
            self.assertEqual(output.read_bytes(), original)
            (root / "test" / "2.png").unlink()
            with self.assertRaises(ValueError):
                TestImages(root, 11)

    def test_published_metrics(self):
        reports = Path(__file__).resolve().parent / "reports"
        report = json.loads((reports / "validation.json").read_text())
        self.assertEqual(tuple(report["classes"]), CLASSES)
        with (reports / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        for result in report["results"]:
            matrix = torch.tensor(result["confusion_matrix"])
            self.assertEqual(matrix.sum(1).tolist(), [500] * 10)
            self.assertEqual(matrix.trace().item(), result["correct"])
            self.assertEqual(result["correct"] / report["holdout_size"], result["accuracy"])
            if len(result["models"]) == 1 and result["tta"] == "flip":
                rows = [r for r in history if r["recipe"] + r["seed"] == result["models"][0]]
                self.assertEqual([int(r["epoch"]) for r in rows], list(range(1, 41)))
                self.assertEqual(max(float(r["flip_acc"]) for r in rows), result["accuracy"])

    def test_legacy_split_and_classes(self):
        import cifar10_pred as dual
        self.assertEqual(dual.CLASSES, CLASSES)
        self.assertEqual(dual.parse_args(["--gpus", "0"]).device.type, "cpu")
        with tempfile.TemporaryDirectory() as d:
            with (Path(d) / "trainLabels.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "label"])
                writer.writerows((i + 1, CLASSES[i % 10]) for i in reversed(range(50000)))
            train_set, valid_set = dual.training_split(Path(d))
            self.assertEqual([i for i, _ in valid_set], list(range(1, 5001)))
            self.assertEqual([i for i, _ in train_set], list(range(5001, 50001)))

    def test_cpu_training_and_inference(self):
        torch.manual_seed(42)
        x = torch.randint(256, (20, 3, 32, 32), dtype=torch.uint8)
        y = torch.arange(10).repeat(2)
        self.assertNotEqual(dataset_id(x, y), dataset_id(x.flip(0), y))
        self.assertEqual(jitter(x.float(), 11).shape, x.shape)
        with tempfile.TemporaryDirectory() as d, patch("train.read_training", return_value=(x, y)):
            args = argparse.Namespace(data=Path(d), out=Path(d), device="cpu", full=True,
                                      seed=42, epochs=1, lr=0.003, split_seed=2026,
                                      recipe="enhanced", batch_size=10)
            train(args)
            path = args.out / "final.pt"
            cpu = torch.device("cpu")
            models, configs = load_models([path], cpu)
            self.assertTrue(configs[0]["full"])
            for tta in ("none", "flip", "shift"):
                pred = ensemble(models, x[:2], cpu, tta)
                self.assertEqual(pred.shape, (2,))
                self.assertTrue(all(0 <= k < len(CLASSES) for k in pred.tolist()))
            obj = torch.load(path, map_location=cpu, weights_only=True)
            obj["classes"] = tuple(reversed(CLASSES))
            torch.save(obj, path)
            with self.assertRaises(ValueError):
                load_models([path], cpu)


if __name__ == "__main__":
    unittest.main()
