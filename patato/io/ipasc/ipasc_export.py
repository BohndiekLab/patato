import uuid

import numpy as np
import pacfish as pf
from pacfish import MetaDatum

# IPASC has nowhere to put these, but PATATO needs them to process a scan the same
# way after reading it back, so they are stored as custom metadata.
CORRECTION_FACTOR_KEY = "patato_correction_factor"
IMPULSE_RESPONSE_KEY = "patato_impulse_response"


class PatHDF5AdapterToIPASCFormat(pf.BaseAdapter):
    """Convert a PATATO HDF5 file to IPASC, which uses SI units."""

    def __init__(self, hdf5_file):
        self.hdf5_file = hdf5_file
        super().__init__()
        for key, name in (
            (CORRECTION_FACTOR_KEY, "OverallCorrectionFactor"),
            (IMPULSE_RESPONSE_KEY, "irf"),
        ):
            if name in hdf5_file:
                self.add_custom_meta_datum_field(key, np.asarray(hdf5_file[name]))

    def generate_binary_data(self) -> np.ndarray:
        # PATATO: [frames, wavelengths, detectors, samples]
        # IPASC: [detectors, samples, wavelengths, frames]
        return np.transpose(np.asarray(self.hdf5_file["raw_data"]), (2, 3, 1, 0))

    def generate_device_meta_data(self) -> dict:
        device_metadata_creator = pf.DeviceMetaDataCreator()
        for array_element in np.asarray(self.hdf5_file["GEOMETRY"]):
            det_element = pf.DetectionElementCreator()
            det_element.set_detector_position(array_element)
            device_metadata_creator.add_detection_element(det_element.get_dictionary())
        return device_metadata_creator.finalize_device_meta_data()

    def _read(self, name):
        """Return a dataset, or None if it is missing or holds no values."""
        if name not in self.hdf5_file:
            return None
        value = np.asarray(self.hdf5_file[name], dtype=float)
        return None if np.all(np.isnan(value)) else value

    def set_metadata_value(self, metadata_tag: MetaDatum) -> object:
        tags = pf.MetadataAcquisitionTags
        data = self.hdf5_file["raw_data"]
        if metadata_tag == tags.UUID:
            return str(uuid.uuid4())
        if metadata_tag == tags.ENCODING:
            return "raw"
        if metadata_tag == tags.COMPRESSION:
            return "none"
        if metadata_tag == tags.DATA_TYPE:
            return str(data.dtype)
        if metadata_tag == tags.DIMENSIONALITY:
            return "time"
        if metadata_tag == tags.SIZES:
            frames, wavelengths, detectors, samples = data.shape
            return np.array([detectors, samples, wavelengths, frames])
        if metadata_tag == tags.AD_SAMPLING_RATE:
            return float(data.attrs["fs"])
        if metadata_tag == tags.SPEED_OF_SOUND:
            speed = self.hdf5_file.attrs.get("speedofsound")
            return None if speed is None else float(speed)
        if metadata_tag == tags.ACQUISITION_WAVELENGTHS:
            return np.asarray(self.hdf5_file["wavelengths"], dtype=float) * 1e-9
        if metadata_tag == tags.PULSE_ENERGY:
            # Relative values: PATATO does not record the energy in joules
            return self._read("OverallCorrectionFactor")
        if metadata_tag == tags.TEMPERATURE_CONTROL:
            temperature = self._read("TEMPERATURE")  # Celsius
            return None if temperature is None else temperature + 273.15
        if metadata_tag == tags.MEASUREMENT_TIMESTAMPS:
            ticks = self._read("timestamp")  # 100 ns
            return None if ticks is None else ticks * 1e-7
        if metadata_tag == tags.MEASUREMENT_SPATIAL_POSES:
            z_position = self._read("Z-POS")  # [frames, wavelengths], in mm
            if z_position is None:
                return None
            # One [x, y, z, roll, pitch, yaw] per frame, with y the scan direction
            poses = np.zeros((z_position.shape[0], 6))
            poses[:, 1] = z_position[:, 0] * 1e-3
            return poses
        return None
