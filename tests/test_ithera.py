#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import unittest

import matplotlib.pyplot as plt
import numpy as np

from patato import DefaultMSOTPreProcessor, PAData, ReferenceBackprojection, iTheraMSOT


class TestITheraImport(unittest.TestCase):
    def test_overall_processing(self):
        # matplotlib.use('Agg')
        pa_1 = PAData(iTheraMSOT("test_data_ithera/Scan_9"))
        pa_2 = PAData.from_hdf5("test_data.hdf5")

        self.assertEqual(pa_1.get_scan_name(), pa_2.get_scan_name())
        self.assertEqual(
            pa_1.scan_reader.get_scan_comment(), pa_2.scan_reader.get_scan_comment()
        )

        self.assertEqual(pa_1.get_scan_reconstructions(), {})
        pa_2.set_default_recon()

        pa_2.get_scan_reconstructions().imshow(return_scalebar_dimension=True)
        plt.close()

        us = pa_1.get_ultrasound()
        self.assertEqual(len(us), 0)

        us = pa_2.get_ultrasound()
        self.assertEqual(len(us), 0)

        time_factor = 3
        detector_factor = 2

        preproc = DefaultMSOTPreProcessor(
            time_factor=time_factor, detector_factor=detector_factor
        )
        recon = ReferenceBackprojection(
            field_of_view=(0.025, 0.025, 0.025), n_pixels=(333, 333, 1)
        )

        new_t1, d1, _ = preproc.run(pa_1.get_time_series()[0:1, 0:1], pa_1[0:1, 0:1])
        _rec1, _, _ = recon.run(new_t1, pa_1[0:1, 0:1], 1500, **d1)

        new_t2, d2, _ = preproc.run(pa_2.get_time_series()[0:1, 0:1], pa_2[0:1, 0:1])
        _rec2, _, _ = recon.run(new_t2, pa_2[0:1, 0:1], 1500, **d2)

        self.assertTrue(
            np.all(
                pa_1.get_time_series().raw_data == pa_2.get_time_series().raw_data[:, 0]
            )
        )
        # float32 pipeline output: atol=1e-8 (np.allclose's default) is tighter
        # than float32 precision itself for values in this range, and the jax
        # CPU backend's parallel reductions aren't bit-reproducible run to run.
        self.assertTrue(
            np.allclose(new_t1.raw_data[()], new_t2.raw_data[()], rtol=1e-5, atol=1e-5)
        )

        # test iannotation import
        rois_1 = [roi.points for roi in pa_1.get_rois().values()]
        rois_2 = [roi.points for roi in pa_2.get_rois().values()]
        self.assertTrue(
            all(
                np.allclose(roi1, roi2)
                for roi1, roi2 in zip(rois_1, rois_2, strict=False)
            )
        )
