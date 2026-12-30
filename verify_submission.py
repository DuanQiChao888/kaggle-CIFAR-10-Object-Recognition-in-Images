"""Check the archived Kaggle submission offline using only the standard library."""

import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(path, classes, expected_sha256, rows=300_000):
    data = path.read_bytes()
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["id", "label"]:
        raise ValueError("Expected exactly the columns id,label")
    count = 0
    for count, row in enumerate(reader, start=1):
        if len(row) != 2 or row[0] != str(count):
            raise ValueError(f"Expected image ID {count} and a single label")
        if row[1] not in classes:
            raise ValueError(f"Unknown label for image ID {count}")
    if count != rows:
        raise ValueError(f"Expected {rows} predictions, got {count}")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError("CSV differs from the scored submission in reports/kaggle.json")
    return count, digest


def main():
    def report(name):
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

    submission = report("kaggle.json")["submission"]
    classes = set(report("validation.json")["classes"])
    if len(classes) != 10:
        raise ValueError("Expected ten CIFAR-10 classes")
    count, digest = verify(ROOT / submission["repository_path"], classes, submission["sha256"])
    print(f"Kaggle #{submission['id']}: {count:,} predictions verified")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
