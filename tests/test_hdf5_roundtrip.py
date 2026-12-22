#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import shutil
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from patato import PAData
from patato.io.hdf.hdf5_interface import HDF5Writer

try:
    import pacfish as pf
except ImportError:
    pf = None


class TestHDF5RoundTrip(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "source.hdf5"
        self.output = self.folder / "output.hdf5"
        shutil.copy("test_data.hdf5", self.source)
        with h5py.File(self.source, "a") as file:
            # Not the usual default, so that a lost value is noticed
            HDF5Writer(file).set_speed_of_sound(1490.0)

    def save_and_reload(self, pa):
        pa.save_hdf5(self.output)
        reloaded = PAData.from_hdf5(self.output)
        self.addCleanup(reloaded.close)
        return reloaded

    def test_save_and_reload(self):
        pa = PAData.from_hdf5(self.source)
        self.addCleanup(pa.close)
        new = self.save_and_reload(pa)

        # Timestamps are floats in seconds, so allow for rounding
        np.testing.assert_allclose(
            new.get_timestamps(), pa.get_timestamps(), rtol=0, atol=1e-4
        )
        self.assertEqual(new.get_speed_of_sound(), 1490.0)
        self.assertEqual(new.get_scan_name(), pa.get_scan_name())
        self.assertEqual(new.get_scan_datetime(), pa.get_scan_datetime())
        self.assertEqual(new.get_sampling_frequency(), pa.get_sampling_frequency())
        np.testing.assert_array_equal(new.get_wavelengths(), pa.get_wavelengths())
        np.testing.assert_array_equal(
            new.get_time_series().raw_data, pa.get_time_series().raw_data
        )

        self.assertEqual(new.get_rois().keys(), pa.get_rois().keys())
        for name, roi in pa.get_rois().items():
            np.testing.assert_allclose(new.get_rois()[name].points, roi.points)

        pa.set_default_recon()
        new.set_default_recon()
        np.testing.assert_array_equal(
            new.get_scan_reconstructions().raw_data,
            pa.get_scan_reconstructions().raw_data,
        )

    def test_scan_without_date(self):
        with h5py.File(self.source, "a") as file:
            del file.attrs["date"]
        pa = PAData.from_hdf5(self.source)
        self.addCleanup(pa.close)
        self.assertTrue(np.isnan(self.save_and_reload(pa).get_scan_datetime()))

    def test_date_saved_as_none(self):
        with h5py.File(self.source, "a") as file:
            file.attrs["date"] = "None"
        pa = PAData.from_hdf5(self.source)
        self.addCleanup(pa.close)
        self.assertTrue(np.isnan(pa.get_scan_datetime()))


@unittest.skipIf(pf is None, "pacfish is not installed")
class TestIPASCRoundTrip(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        # [detectors, samples, wavelengths, frames]
        self.data = np.random.default_rng(0).random((16, 100, 3, 2))

    def load_save_reload(self, **metadata):
        from patato.io.ipasc.read_ipasc import IPASCInterface

        tags = pf.MetadataAcquisitionTags
        acquisition = {
            tags.AD_SAMPLING_RATE.tag: 4e7,
            tags.ACQUISITION_WAVELENGTHS.tag: np.array([700e-9, 800e-9, 900e-9]),
        }
        for name, value in metadata.items():
            acquisition[getattr(tags, name).tag] = value

        device = pf.DeviceMetaDataCreator()
        for i in range(16):
            element = pf.DetectionElementCreator()
            element.set_detector_position(np.array([i * 1e-3, 0, 0]))
            device.add_detection_element(element.get_dictionary())

        source = str(self.folder / "ipasc.hdf5")
        pf.write_data(
            source,
            pf.PAData(
                binary_time_series_data=self.data,
                meta_data_acquisition=acquisition,
                meta_data_device=device.finalize_device_meta_data(),
            ),
        )
        output = self.folder / "output.hdf5"
        PAData(IPASCInterface(source)).save_hdf5(output)
        reloaded = PAData.from_hdf5(output)
        self.addCleanup(reloaded.close)
        return reloaded

    def check_data(self, pa):
        np.testing.assert_allclose(pa.get_wavelengths(), [700, 800, 900])
        np.testing.assert_array_equal(
            pa.get_time_series().raw_data, self.data.transpose(3, 2, 0, 1)
        )
        self.assertEqual(pa.get_sampling_frequency(), 4e7)
        self.assertTrue(np.isnan(pa.get_scan_datetime()))

    def test_minimal_metadata(self):
        pa = self.load_save_reload()
        self.check_data(pa)
        np.testing.assert_array_equal(
            pa.get_overall_correction_factor(), np.ones((2, 3))
        )
        self.assertTrue(pa.is_clinical())

    def test_measurement_metadata(self):
        times = np.arange(6.0).reshape(2, 3)
        pa = self.load_save_reload(MEASUREMENT_TIMESTAMPS=times, OVERALL_GAIN=2.0)
        self.check_data(pa)
        np.testing.assert_allclose(pa.get_timestamps(), times)
        np.testing.assert_array_equal(
            pa.get_overall_correction_factor(), np.full((2, 3), 2.0)
        )


if __name__ == "__main__":
    unittest.main()
