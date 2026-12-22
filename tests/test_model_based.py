#  Copyright (c) Thomas Else 2023-25.
#  License: MIT
import unittest

import numpy as np

import patato as pat
from patato import PAData
from patato.io.json.json_reading import read_reconstruction_preset
from patato.recon.model_based.model_based import resample_irf


class TestModelBased(unittest.TestCase):
    def setUp(self) -> None:
        self.pa = PAData.from_hdf5("test_data.hdf5")

    def tearDown(self) -> None:
        self.pa.close()
        return super().tearDown()

    def test_model_based_reconstruction(self):
        N, fov = (100, 100, 1), (0.025, 0.025, 1)
        mb = pat.ModelBasedReconstruction(N, fov, pa_example=self.pa, iter_lim=100)
        rec, _, _ = mb.run(self.pa.get_time_series(), self.pa)
        self.assertAlmostEqual(np.mean(rec.values), 17.165944017890236, 2)
        self.assertEqual(rec.shape, (1, 2, 1, 100, 100))

    def reconstruct_with_preset(self, time_factor):
        preset = {
            "PREPROCESSING_ALGORITHM": "Standard Preprocessor",
            "RECONSTRUCTION_ALGORITHM": "Model Based Reconstruction",
            "RECONSTRUCTION_PARAMS": {"gpu": False},
            "IRF": False,
            "HILBERT_TRANSFORM": False,
            "INTERPOLATE_TIME": time_factor,
            "INTERPOLATE_DETECTORS": 1,
            "RECONSTRUCTION_NX": 100,
            "RECONSTRUCTION_NY": 100,
            "RECONSTRUCTION_NZ": 1,
            "RECONSTRUCTION_FIELD_OF_VIEW_X": 0.025,
            "RECONSTRUCTION_FIELD_OF_VIEW_Y": 0.025,
            "RECONSTRUCTION_FIELD_OF_VIEW_Z": 0,
        }
        preprocessor = read_reconstruction_preset(preset)
        pa = self.pa[0:1, 0:1]
        time_series, settings, _ = preprocessor.run(pa.get_time_series(), pa)
        rec, _, _ = preprocessor.children[0].run(time_series, pa, **settings)
        return np.asarray(rec.raw_data)

    def test_preset_with_time_interpolation(self):
        expected = self.reconstruct_with_preset(1)
        result = self.reconstruct_with_preset(3)
        self.assertGreater(np.corrcoef(result.ravel(), expected.ravel())[0, 1], 0.95)


class TestResampleIRF(unittest.TestCase):
    def test_delta_stays_central(self):
        irf = np.zeros(10)
        irf[5] = 1
        result = resample_irf(irf, 30)
        self.assertEqual(result.shape, (30,))
        self.assertEqual(np.argmax(result), 15)
        self.assertAlmostEqual(result.sum(), 1)

    def test_unchanged_without_interpolation(self):
        irf = np.arange(10.0)
        np.testing.assert_array_equal(resample_irf(irf, 10), irf)
