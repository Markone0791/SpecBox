"""Run with python -m unittest -v test_specbox from this directory."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from PIL import Image
import specbox as app


class RegressionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.box = dict(cls=0, x1=1, y1=2, x2=22, y2=25)

    def picture(self, name="signal.png", value=60):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (80, 40), value).save(path)
        return str(path)

    def label(self, path):
        return Path(app.work_paths(str(self.root), path))

    def test_single_image(self):
        out = self.root / "out"
        app.export_yolo([self.picture()], ["A"], str(out),
                        lambda p: ([self.box], (80, 40)), copy_images=True)
        self.assertTrue((out / "images/signal.png").exists())
        self.assertEqual((out / "labels/signal.txt").read_text().split()[0], "0")
        self.assertNotRegex((out / "data.yaml").read_text("utf8"), r"(?m)^val:")

    def test_repeated_names(self):
        originals = {}
        for i in range(3):
            p = self.picture(f"{i}/signal.png", i * 50)
            originals[p] = Path(p).read_bytes()
            jp = self.label(p)
            jp.parent.mkdir(parents=True)
            jp.write_text(json.dumps(dict(boxes=[self.box])))
        src = str(self.root)
        for build in (lambda: app.build_train_dataset(src, ["A"]),
                      lambda: app.build_train_dataset_multi([src], src, ["A"])):
            info = build()
            base = Path(info["dir"])
            images = list((base / "images").glob("*/*.png"))
            self.assertCountEqual([p.read_bytes() for p in images], originals.values())
            for p in images:
                self.assertTrue((base / "labels" / p.parent.name / (p.stem + ".txt")).exists())
            self.assertEqual(originals, {p: Path(p).read_bytes() for p in originals})

    def predict(self, names, classes):
        path = self.picture()
        box = Obj(cls=[1], xyxy=[[1, 2, 22, 25]])
        model = Obj(names=names, predict=lambda **kw: [Obj(orig_shape=(40, 80), boxes=[box])])
        with patch.dict(sys.modules, {"ultralytics": Obj(YOLO=lambda _: model)}):
            return app.prelabel_folder("mock", str(self.root), [path], classes)

    def test_new_class(self):
        classes = ["A"]
        self.predict({0: "A", 1: "B"}, classes)
        self.assertEqual(classes, ["A", "B"])
        self.assertEqual(json.loads((self.root / "_specbox/classes.json").read_text()), classes)
        label = json.loads(self.label(self.root / "signal.png").read_text())
        self.assertEqual(label["boxes"][0]["cls"], 1)

    def test_reordered_classes(self):
        self.predict({0: "B", 1: "A"}, ["A", "B"])
        label = json.loads(self.label(self.root / "signal.png").read_text())
        self.assertEqual(label["boxes"][0]["cls"], 0)

    def test_generic_classes(self):
        classes = ["A", "B"]
        self.predict({0: "类别0", 1: "类别1"}, classes)
        self.assertEqual(classes, ["A", "B"])

    def test_invalid_annotation(self):
        p = self.label(self.picture())
        p.parent.mkdir(parents=True)
        p.write_text("{")
        self.assertEqual(self.predict({1: "A"}, ["A"])["failed"], 1)
        self.assertEqual(p.read_text(), "{")
        with self.assertRaises(ValueError):
            app._collect_items(str(self.root), include_empty=True)

    def test_interrupted_write(self):
        path = self.root / "data.json"
        path.write_text("[]")
        with self.assertRaises(OSError):
            with app.atomic_json(path) as f:
                f.write("[")
                raise OSError("interrupted")
        self.assertEqual(path.read_text(), "[]")
        self.assertEqual(list(self.root.iterdir()), [path])
