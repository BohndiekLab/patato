#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import sys
import unittest
from os.path import exists, join, split
from unittest import mock

import numpy as np

from patato import PreProcessor, SpectralUnmixer
from patato.io.json.json_reading import read_reconstruction_preset, read_unmixing_preset
from patato.processing.gpu_preprocessing_algorithm import GPUMSOTPreProcessor
from patato.processing.preprocessing_algorithm import NumpyPreProcessor
from patato.recon import get_default_recon_preset


class TestJSONLoading(unittest.TestCase):
    def test_load_recon_preset(self):
        folder, _ = split(__file__)
        pipeline = read_reconstruction_preset(
            join(folder, "../patato/recon/recon_presets/backproject_standard_xz.json")
        )

        self.assertIn(
            type(pipeline), [PreProcessor, NumpyPreProcessor, GPUMSOTPreProcessor]
        )

    def test_default_recon_preset_without_gpu(self):
        # pyopencl is installed, but the only device is a CPU.
        opencl = mock.MagicMock()
        opencl.get_platforms.return_value = [mock.MagicMock()]
        opencl.get_platforms()[0].get_devices.return_value = []

        angles = np.linspace(0, np.pi, 16)
        for radius in [0.0405, 0.06]:
            geometry = np.zeros((16, 3))
            geometry[:, 0] = radius * np.cos(angles)
            geometry[:, 2] = radius * np.sin(angles)
            data = mock.MagicMock()
            data.get_scan_geometry.return_value = geometry

            with mock.patch.dict(sys.modules, {"pyopencl": opencl}):
                preset = get_default_recon_preset(data)
            self.assertTrue(exists(preset), preset)

    def test_load_unmixed_preset(self):
        folder, _ = split(__file__)
        pipeline = read_unmixing_preset(
            join(folder, "../patato/unmixing/unmix_presets/haemoglobin.json"),
            None,
            WAVELENGTHS=[700, 900],
        )

        self.assertEqual(type(pipeline), SpectralUnmixer)


if __name__ == "__main__":
    unittest.main()
