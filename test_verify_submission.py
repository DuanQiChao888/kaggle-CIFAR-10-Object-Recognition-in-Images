"""Offline CSV checks with no PyTorch or image dependencies."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from verify_submission import main, verify, verify_format


class SubmissionTests(unittest.TestCase):
    classes = {"cat", "dog"}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "predictions.csv"

    def test_format_and_byte_identity(self):
        csv = b"id,label\n1,cat\n2,dog\n"
        self.path.write_bytes(csv)
        digest = hashlib.sha256(csv).hexdigest()
        self.assertEqual(verify(self.path, self.classes, digest, 2), (2, digest))
        self.path.write_bytes(csv.replace(b"\n", b"\r\n"))
        self.assertEqual(verify_format(self.path, self.classes, 2)[0], 2)
        with self.assertRaisesRegex(ValueError, "CRLF"):
            verify(self.path, self.classes, digest, 2)

    def test_invalid_csv(self):
        for data in (
            b"label,id\n1,cat\n2,dog\n",
            b"id,label\n1,cat\n1,dog\n",
            b"id,label\n1,cat\n2,owl\n",
            b"id,label\n1,cat\n2,dog,extra\n",
            b"id,label\n1,cat\n",
            b"id,label\n1,cat\n2,dog\n3,cat\n",
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.path.write_bytes(data)
                verify_format(self.path, self.classes, 2)

    def test_cli_distinguishes_custom_predictions_from_archive(self):
        with self.path.open("w", encoding="utf-8", newline="") as stream:
            stream.write("id,label\n")
            stream.writelines(f"{i},cat\n" for i in range(1, 300_001))
        reports = self.path.parent / "reports"
        reports.mkdir()
        labels = ["cat", "dog"] + [str(i) for i in range(8)]
        (reports / "validation.json").write_text(json.dumps({"classes": labels}), encoding="utf-8")
        scored = {
            "id": 123,
            "repository_path": self.path.name,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
        }
        (reports / "kaggle.json").write_text(json.dumps({"submission": scored}), encoding="utf-8")
        with patch("verify_submission.ROOT", self.path.parent):
            with redirect_stdout(io.StringIO()) as output:
                main([])
            self.assertIn("Kaggle #123", output.getvalue())
            self.path.write_bytes(self.path.read_bytes().replace(b"1,cat", b"1,dog", 1))
            with redirect_stdout(io.StringIO()) as output:
                main([str(self.path)])
            self.assertIn("Format only", output.getvalue())
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as exc:
                main([str(self.path), "--match-scored"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("differs", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
