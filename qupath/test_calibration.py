"""Model-free calibration regression tests (run with the bridge's Python environment)."""

import contextlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import hepatocyte_qupath_inference as bridge


def fake_slide(x=None, y=None):
    properties = {}
    if x is not None:
        properties["openslide.mpp-x"] = x
    if y is not None:
        properties["openslide.mpp-y"] = y
    return SimpleNamespace(properties=properties)


class CalibrationTests(unittest.TestCase):
    def test_known_20x_and_40x(self):
        for mpp, read_size, area, perimeter in (
            (0.50, 256, 100, 40),
            (0.25, 512, 25, 20),
            (0.465, round(512 / (0.465 / 0.25)), 86.49, 37.2),
        ):
            with self.subTest(mpp=mpp):
                slide = fake_slide(str(mpp), str(mpp))
                self.assertEqual(bridge.get_slide_mpp(slide), mpp)
                self.assertEqual(round(512 / bridge.compute_mpp_scale(slide, 0.25)), read_size)
                morph = bridge._compute_cell_morphometrics(
                    [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], mpp
                )
                self.assertAlmostEqual(morph["area_um2"], area)
                self.assertAlmostEqual(morph["perimeter_um"], perimeter)

    def test_missing_invalid_and_anisotropic_metadata(self):
        for x, y in ((None, None), (None, .50), (.50, None), (0, .50),
                     (float("nan"), .50), (float("inf"), .50), (.25, .50),
                     ("bad", .50), (-1, .50)):
            with self.subTest(x=x, y=y):
                with self.assertRaises(bridge.CalibrationError):
                    bridge.get_slide_mpp(fake_slide(x, y))
                with self.assertRaises(bridge.CalibrationError):
                    bridge.compute_mpp_scale(fake_slide(x, y), .25)

    def test_invalid_scalar_and_target(self):
        for value in (None, 0, -1, "bad", True, math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(bridge.CalibrationError):
                    bridge.require_positive_mpp(value, "MPP")
                with self.assertRaises(bridge.CalibrationError):
                    bridge.compute_mpp_scale(fake_slide(.50, .50), value)
                with self.assertRaises(bridge.CalibrationError):
                    bridge._compute_cell_morphometrics([], value)

    def test_rounding_only_difference(self):
        self.assertAlmostEqual(bridge.get_slide_mpp(fake_slide(.50, .5000001)), .50000005)

    def test_cli_refuses_unverified_slide_before_loading_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            slide_file, model_file = root / "slide.svs", root / "model.pth"
            slide_file.touch()
            model_file.touch()
            req, out, xlsx = root / "req.json", root / "out.geojson", root / "out.xlsx"
            req.write_text(json.dumps({
                "slide_path": str(slide_file), "model_path": str(model_file),
                "rois": [{"x": 0, "y": 0, "w": 512, "h": 512}],
                "output_xlsx_path": str(xlsx),
            }))
            for x, y in ((None, None), (None, .5), (.5, None), (.25, .5)):
                slide = fake_slide(x, y)
                slide.level_dimensions = [(1024, 1024)]
                from unittest.mock import Mock
                slide.close = Mock()
                with self.subTest(x=x, y=y), \
                     patch.object(bridge.sys, "argv", ["bridge", str(req), str(out)]), \
                     patch.object(bridge, "resolve_device", return_value="cpu"), \
                     patch.object(bridge.openslide, "OpenSlide", return_value=slide), \
                     patch.object(bridge, "load_model") as model, \
                     contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(bridge.main(), 2)
                    self.assertIn("ERROR: calibration:", err.getvalue())
                    model.assert_not_called()
                    slide.close.assert_called_once()
                    self.assertFalse(out.exists())
                    self.assertFalse(xlsx.exists())

    def test_valid_cli_reports_measured_and_target_mpp_separately(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            slide_file, model_file = root / "slide.svs", root / "model.pth"
            slide_file.touch()
            model_file.touch()
            req, out, xlsx = root / "req.json", root / "out.geojson", root / "out.xlsx"
            req.write_text(json.dumps({
                "slide_path": str(slide_file), "model_path": str(model_file),
                "rois": [{"x": 0, "y": 0, "w": 512, "h": 512}],
                "output_xlsx_path": str(xlsx),
            }))
            slide = fake_slide(.50, .50)
            slide.level_dimensions = [(1024, 1024)]
            from unittest.mock import Mock
            slide.close = Mock()
            with patch.object(bridge.sys, "argv", ["bridge", str(req), str(out)]), \
                 patch.object(bridge, "resolve_device", return_value="cpu"), \
                 patch.object(bridge.openslide, "OpenSlide", return_value=slide), \
                 patch.object(bridge, "load_model"), \
                 patch.object(bridge, "run_roi", return_value=(None, None, 1)), \
                 patch.object(bridge, "mask_to_features", return_value=([], {}, {"mean_confidence": None, "mean_entropy_bits": None, "uncertain_pct": 0})) as export, \
                 patch.object(bridge, "write_excel_report") as excel:
                self.assertEqual(bridge.main(), 0)
                self.assertEqual(export.call_args.kwargs["mpp_um"], .50)
                for meta in (json.loads(out.read_text())["metadata"], excel.call_args.kwargs["metadata"]):
                    self.assertEqual(meta["slide_mpp_x_um"], .50)
                    self.assertEqual(meta["slide_mpp_y_um"], .50)
                    self.assertEqual(meta["slide_mpp_um"], .50)
                    self.assertEqual(meta["target_mpp"], .25)
                    self.assertEqual(meta["calibration_source"], "OpenSlide level-0 metadata")
                slide.close.assert_called_once()

    def test_import_rejects_missing_or_invalid_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            req, out = root / "req.json", root / "out.geojson"
            for mode in ("pipeline_dir", "mask_file", "labelme_json"):
                for extras in ({}, {"mpp_um": 0}, {"mpp_um": "NaN"}):
                    req.write_text(json.dumps({"mode": mode, "source_path": str(root / "absent"), **extras}))
                    with self.subTest(mode=mode, extras=extras), contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(bridge.run_import_outputs(req, out), 2)
                        self.assertIn("destination mpp_um", err.getvalue())
                        self.assertFalse(out.exists())

    def test_labelme_import_uses_destination_grid_after_transform(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, req, out = root / "labels.json", root / "req.json", root / "out.geojson"
            source.write_text(json.dumps({"shapes": [{"label": "normal",
                "points": [[0, 0], [10, 0], [10, 10], [0, 10]]}]}))
            req.write_text(json.dumps({"mode": "labelme_json", "source_path": str(source),
                "mpp_um": .25, "scale_factor": 2}))
            self.assertEqual(bridge.run_import_outputs(req, out), 0)
            result = json.loads(out.read_text())
            self.assertEqual(len(result["features"]), 1)
            measurements = result["features"][0]["properties"]["measurements"]
            self.assertEqual(measurements["Area (µm²)"], 25)
            self.assertEqual(measurements["Perimeter (µm)"], 20)
            self.assertEqual(result["metadata"]["calibration_source"], "caller-provided destination-grid mpp_um")


if __name__ == "__main__":
    unittest.main()
