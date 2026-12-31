"""Check a CIFAR-10 prediction CSV offline. Defaults to the scored submission."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify_format(path, classes, rows=300_000):
    """Check IDs and labels, then return the row count and the file's SHA-256."""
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
    return count, hashlib.sha256(data).hexdigest()


def verify(path, classes, expected_sha256, rows=300_000):
    """Require a structurally valid CSV with the exact recorded bytes."""
    count, digest = verify_format(path, classes, rows)
    if digest != expected_sha256:
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected_sha256:
            raise ValueError("CSV differs only in CRLF line endings. Exact verification requires LF.")
        raise ValueError("CSV differs from the scored submission in reports/kaggle.json")
    return count, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Check the format of your own CSV")
    parser.add_argument(
        "--match-scored", action="store_true",
        help="Also require the exact SHA-256 of the scored Kaggle submission",
    )
    args = parser.parse_args(argv)

    def report(name):
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

    try:
        classes = set(report("validation.json")["classes"])
        if len(classes) != 10:
            raise ValueError("Expected ten CIFAR-10 classes")
        if args.csv is None or args.match_scored:
            submission = report("kaggle.json")["submission"]
            path = args.csv or ROOT / submission["repository_path"]
            count, digest = verify(path, classes, submission["sha256"])
            print(f"Kaggle #{submission['id']}: {count:,} predictions verified")
            if args.csv is not None:
                print("Exact match with the scored CSV.")
        else:
            count, digest = verify_format(args.csv, classes)
            print(f"Format only: {count:,} valid predictions. No comparison with the scored CSV.")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
