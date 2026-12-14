import tempfile
import unittest
from pathlib import Path

from attrilens.dataset import inspect, split_items


def item(ident, group=None):
    return {"item_id": ident, "source_id": "source", "source_item_id": ident,
            "category": "clothing", "item_type": "shirt", "group_id": group}


class DatasetTests(unittest.TestCase):
    def test_exact_duplicates_and_declared_groups_cannot_leak(self):
        items = [item("a", "same"), item("b", "same"), item("c"), item("d")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in (("a.jpg", b"same"), ("c.jpg", b"same"), ("b.jpg", b"b"), ("d.jpg", b"d")):
                (root / name).write_bytes(content)
            images = [{"image_id": x["item_id"], "item_id": x["item_id"], "path": x["item_id"] + ".jpg"} for x in items]
            report = inspect(root, items, images)
            self.assertEqual(report["errors"], [])
            split = {x["item_id"]: x["split"] for x in split_items(items, report["duplicate_groups"], 42)}
            self.assertEqual(split["a"], split["b"])
            self.assertEqual(split["a"], split["c"])
            self.assertEqual(split, {x["item_id"]: x["split"] for x in split_items(items, report["duplicate_groups"], 42)})

    def test_invalid_reference_path_and_hash_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "x.jpg").write_bytes(b"x")
            images = [{"image_id": "x", "item_id": "a", "path": "x.jpg", "sha256": "bad"},
                      {"image_id": "y", "item_id": "a", "path": "../outside"},
                      {"image_id": "z", "item_id": "missing", "path": "x.jpg"}]
            errors = inspect(root, [item("a")], images)["errors"]
            self.assertTrue(any("sha256 mismatch" in e for e in errors))
            self.assertTrue(any("inside dataset root" in e for e in errors))
            self.assertTrue(any("unknown item_id" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
