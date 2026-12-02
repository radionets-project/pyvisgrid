"""Generate ``point_source.uvh5``, a pyvisgen UVH5 test file with a known
dirty image.

The sky is a single unpolarized point source of flux ``FLUX`` (Jy) in
pixel ``[IMG_SIZE // 2, IMG_SIZE // 2]``, which is exactly the phase centre
(l = m = 0) of the pyvisgen image grid. The simulation uses no noise, no
primary beam (``corrupted=False``), no polarization, and the CASA/WSClean
convention (``normalize=False``), i.e. an unpolarized 1 Jy source gives
``XX = YY = 1 Jy``.

Therefore, the file contains

    V_11 = V_22 = FLUX + 0j,   V_12 = V_21 = 0,   weights = 1

for every measurement, and with Stokes I = (XX + YY) / 2 the dirty image
(normalized by the sum of weights) has its peak value ``FLUX`` (Jy/beam) in
pixel ``[IMG_SIZE // 2, IMG_SIZE // 2]``, independent of the weighting.

Requires pyvisgen. Run from the repository root:

    python tests/data/generate_point_source_uvh5.py
"""

import datetime
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from pyvisgen.io.datawriters import UVH5Writer
from pyvisgen.simulation import Observation, vis_loop

OUTPUT_FILE = Path(__file__).parent / "point_source.uvh5"

FLUX = 1.0  # Jy
IMG_SIZE = 64
FOV = 0.024  # arcsec

OBS_PARAMS = {
    "src_ra": 15.0,  # transits the VLBA (LST ~ 14 deg) at the start time
    "src_dec": 45.0,
    "start_time": datetime.datetime(2026, 1, 21, 0, 0, 0),
    "scan_duration": 400,
    "num_scans": 6,
    "scan_separation": 120,
    "integration_time": 60,
    "ref_frequency": 15.7e9,
    "frequency_offsets": [0.0],
    "bandwidths": [1e8],
    "fov": FOV,
    "image_size": IMG_SIZE,
    "array_layout": "vlba",
    "corrupted": False,
    "device": "cpu",
    "polarization": None,
}


def main() -> None:
    sky = torch.zeros((1, IMG_SIZE, IMG_SIZE), dtype=torch.float64)
    sky[0, IMG_SIZE // 2, IMG_SIZE // 2] = FLUX

    obs = Observation(**OBS_PARAMS)
    # l and m of the centre pixel are zero up to floating point rounding
    pixel_res = np.deg2rad(FOV / 3600) / IMG_SIZE
    assert torch.all(obs.lm[IMG_SIZE // 2, IMG_SIZE // 2].abs() < 1e-9 * pixel_res), (
        "Point source is not located at the phase centre."
    )

    vis = vis_loop(
        obs,
        sky,
        noise_level=0,
        mode="full",
        batch_size="auto",
        normalize=False,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        with UVH5Writer(output_path=Path(tmp_dir), dataset_type="test") as writer:
            writer.write(vis, obs, index=0, sky=sky, normalize=False)

        tmp_file = Path(tmp_dir) / "test_0.uvh5"

        # older pyvisgen versions do not store the polarization mode
        with h5py.File(tmp_file, "a") as f:
            if "polarization" not in f["obs"]:
                f["obs"].create_dataset("polarization", data=obs.polarization or "")

        OUTPUT_FILE.write_bytes(tmp_file.read_bytes())

    # sanity check of the written file
    with h5py.File(OUTPUT_FILE) as f:
        v = f["visibilities"]
        assert np.allclose(v["V_11"][()], FLUX)
        assert np.allclose(v["V_22"][()], FLUX)
        assert np.allclose(v["V_12"][()], 0)
        assert np.allclose(v["V_21"][()], 0)
        n_meas, n_chan = v["V_11"].shape
        assert n_meas > 0, "No valid baselines, check source position and time."

    print(f"Wrote {OUTPUT_FILE} ({n_meas} measurements, {n_chan} channel(s)).")


if __name__ == "__main__":
    main()
