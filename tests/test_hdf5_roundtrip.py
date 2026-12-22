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


@unittest.skipIf(pf is None, "pacfish is not installed")
class TestIPASCExport(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        # Not a .hdf5 name, so the default output name must not overwrite it
        self.source = str(self.folder / "scan.h5")
        shutil.copy("test_data.hdf5", self.source)
        self.make_measurements(3)

    def make_measurements(self, frames):
        """Give the scan a different value for every measurement."""
        rng = np.random.default_rng(0)
        with h5py.File(self.source, "a") as file:
            self.replace(file, "raw_data", rng.integers(0, 1000, (frames, 2, 256, 50)))
            self.replace(
                file, "timestamp", np.arange(2.0 * frames).reshape(frames, 2) * 1e7
            )
            self.replace(
                file, "TEMPERATURE", 30 + np.arange(2.0 * frames).reshape(frames, 2)
            )
            self.replace(file, "OverallCorrectionFactor", rng.random((frames, 2)) + 1)
            self.replace(
                file, "Z-POS", np.repeat(10.0 + np.arange(frames)[:, None], 2, axis=1)
            )
            for name in ["RUN", "REPETITION"]:
                self.replace(file, name, np.zeros((frames, 2), dtype=int))
            file.attrs["speedofsound"] = 1490.0

    @staticmethod
    def replace(file, name, value):
        attributes = dict(file[name].attrs)
        del file[name]
        file[name] = value
        file[name].attrs.update(attributes)

    def test_single_frame(self):
        from patato.io.ipasc.read_ipasc import IPASCInterface

        self.make_measurements(1)
        imported = PAData(IPASCInterface(self.export()))
        np.testing.assert_allclose(imported.get_z_positions(), [[10.0, 10.0]])

    def export(self):
        from patato.io.ipasc import export_to_ipasc

        export_to_ipasc(self.source)
        return str(self.folder / "scan_ipasc.hdf5")

    def test_export_follows_ipasc(self):
        exported = pf.load_data(self.export())
        self.assertEqual(exported.binary_time_series_data.shape, (256, 50, 2, 3))
        np.testing.assert_allclose(
            exported.get_acquisition_wavelengths(), [7.0e-7, 7.3e-7]
        )
        np.testing.assert_allclose(
            exported.get_temperature(), 303.15 + np.arange(6.0).reshape(3, 2)
        )
        np.testing.assert_allclose(
            exported.get_measurement_spatial_poses()[:, 1], [0.010, 0.011, 0.012]
        )
        np.testing.assert_allclose(
            exported.get_measurement_time_stamps(), np.arange(6.0).reshape(3, 2)
        )
        for tag in pf.MetadataAcquisitionTags.TAGS:
            value = exported.get_acquisition_meta_datum(tag)
            if value is not None:
                self.assertTrue(tag.evaluate_value_range(value), tag.tag)

    def test_export_and_import(self):
        from patato.io.ipasc.read_ipasc import IPASCInterface

        original = PAData.from_hdf5(self.source)
        self.addCleanup(original.close)
        imported = PAData(IPASCInterface(self.export()))
        for getter in [
            "get_wavelengths",
            "get_timestamps",
            "get_overall_correction_factor",
            "get_impulse_response",
            "get_scan_geometry",
            "get_z_positions",
        ]:
            np.testing.assert_allclose(
                getattr(imported, getter)(), getattr(original, getter)(), err_msg=getter
            )
        np.testing.assert_allclose(
            imported.scan_reader.get_temperature(),
            original.scan_reader.get_temperature(),
        )
        np.testing.assert_array_equal(
            imported.get_time_series().raw_data, original.get_time_series().raw_data
        )
        self.assertEqual(imported.get_speed_of_sound(), 1490.0)
        self.assertEqual(
            imported.get_sampling_frequency(), original.get_sampling_frequency()
        )


if __name__ == "__main__":
    unittest.main()
