#  Copyright (c) Thomas Else 2023-25.
#  Copyright (c) Janek Grohl 2023.
#  License: MIT

from os.path import split

import numpy as np
import pacfish as pf

from ..hdf.fileimporter import ReaderInterface
from .ipasc_export import CORRECTION_FACTOR_KEY, IMPULSE_RESPONSE_KEY


class IPASCInterface(ReaderInterface):
    """An interface for datasets in the IPASC format."""

    def _get_rois(self):
        return {}

    def _get_segmentation(self):
        return None

    def _get_datasets(self):
        return None

    def get_speed_of_sound(self):
        speed = self.pa_data.get_speed_of_sound()
        # IPASC also allows a map of speeds, which PATATO cannot use
        return float(speed) if np.size(speed) == 1 and speed is not None else None

    def __init__(self, file_path):
        super().__init__()
        self.scan_name = split(file_path)[-1]
        self.pa_data = pf.load_data(file_path)
        if len(self.pa_data.get_acquisition_wavelengths().shape) == 0:
            self.nwavelengths = 1
        else:
            self.nwavelengths = len(self.pa_data.get_acquisition_wavelengths())
        self.nframes = np.shape(self.pa_data.binary_time_series_data)[3]
        # Optional add here: extract the reconstructed images that are from ViewMSOT.
        # Extract attributes
        self.geometry = self.pa_data.get_detector_position()
        self.nsamples = self.nwavelengths * self.nframes

    def _per_measurement(self, value, default):
        """Return metadata with the shape that PATATO uses, [frames, wavelengths]."""
        shape = (self.nframes, self.nwavelengths)
        if value is None:
            return np.full(shape, default)
        value = np.asarray(value)
        if value.size == 1:
            return np.full(shape, value.item())
        if value.shape == (self.nframes,):
            return np.repeat(value[:, None], self.nwavelengths, axis=1)
        if value.size == self.nframes * self.nwavelengths:
            return value.reshape(shape)
        raise ValueError(
            f"Cannot convert IPASC metadata of shape {value.shape} to {shape}."
        )

    def get_n_samples(self):
        return self.nsamples

    def _get_wavelengths(self):
        wavelengths = np.atleast_1d(self.pa_data.get_acquisition_wavelengths())
        # IPASC specifies metres, PATATO uses nanometres
        if np.all(wavelengths < 1e-3):
            wavelengths = wavelengths * 1e9
        return wavelengths

    def _get_correction_factor(self):
        factor = self.pa_data.get_custom_meta_datum(CORRECTION_FACTOR_KEY)
        if factor is None:
            factor = self.pa_data.get_overall_gain()
        return self._per_measurement(factor, 1.0)

    def get_impulse_response(self):
        irf = self.pa_data.get_custom_meta_datum(IMPULSE_RESPONSE_KEY)
        if irf is not None:
            return np.asarray(irf)
        # IPASC only has a frequency response, so use a delta function
        irf = np.zeros((self.pa_data.binary_time_series_data.shape[1],))
        irf[irf.shape[0] // 2] = 1
        return irf

    def _get_repetition_numbers(self):
        return np.zeros((self.nframes, self.nwavelengths), dtype=int)

    def _get_run_numbers(self):
        return self._per_measurement(np.arange(1, self.nframes + 1), 0)

    def get_scan_datetime(self):
        # IPASC has no scan date
        return np.nan

    def _get_scan_times(self):
        return self._per_measurement(self.pa_data.get_measurement_time_stamps(), np.nan)

    def _get_temperature(self):
        temperature = self._per_measurement(self.pa_data.get_temperature(), np.nan)
        # IPASC specifies kelvin, PATATO uses Celsius
        return np.where(temperature > 150, temperature - 273.15, temperature)

    def _get_pa_data(self):
        raw_data = (
            self.pa_data.binary_time_series_data
        )  # [detectors, samples, wavelengths, frames]
        raw_data = np.swapaxes(
            raw_data, 1, 3
        )  # [detectors, frames, wavelengths, samples]
        raw_data = np.swapaxes(
            raw_data, 0, 2
        )  # [wavelengths, frames, detectors, samples]
        raw_data = np.swapaxes(
            raw_data, 0, 1
        )  # [frames, wavelengths, detectors, samples]
        return raw_data, {"fs": self.pa_data.get_sampling_rate()}

    def _get_sampling_frequency(self):
        return self.pa_data.get_sampling_rate()

    def _get_sensor_geometry(self):
        return self.pa_data.get_detector_position()

    def _get_water_absorption(self):
        return np.zeros((self.nwavelengths,)), 0

    def get_us_data(self):
        return None

    def get_scan_name(self):
        return self.scan_name

    def _get_scanner_z_position(self):
        poses = self.pa_data.get_measurement_spatial_poses()
        if poses is not None:
            poses = np.asarray(poses)
            # A single pose is read back without its frame axis
            if self.nframes == 1 and poses.shape in [(5,), (6,)]:
                poses = poses[None]
            # Poses are [x, y, z, ...], PATATO's scan direction is y
            if poses.ndim > 1 and poses.shape[-1] in (5, 6):
                poses = poses[..., 1] * 1e3  # IPASC uses metres, PATATO mm
        return self._per_measurement(poses, 0.0)

    def get_scan_comment(self):
        return ""
