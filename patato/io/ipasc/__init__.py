#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

from os.path import splitext

import h5py
import pacfish as pf

from .ipasc_export import PatHDF5AdapterToIPASCFormat


def export_to_ipasc(path_to_hdf5, out_path=None):
    if out_path is None:
        out_path = splitext(path_to_hdf5)[0] + "_ipasc.hdf5"

    with h5py.File(path_to_hdf5, "r") as hdf5_file:
        converter = PatHDF5AdapterToIPASCFormat(hdf5_file=hdf5_file)
        pa_data = converter.generate_pa_data()
    pf.write_data(out_path, pa_data)
