# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.15,<2", "zarr>=3.1,<4", "fsspec[http]>=2025.3"]
# ///
"""Refit the EM04654 G0-to-resin similarity and check held-out tissue blocks.

Run uv run fit_kidney_g0.py, then python3 kidney_neuroglancer.py.
Coordinates in the report map EM physical XYZ micrometres to resin physical XYZ micrometres.
"""

import json

import numpy as np
import zarr
from scipy import ndimage, optimize
from scipy.spatial.transform import Rotation

from kidney_neuroglancer import OUTPUT, kidney_stores


def load_region(url, level, region):
    root = zarr.open_group(url, mode="r", zarr_format=2, use_consolidated=False)
    image = root.attrs["multiscales"][0]
    if [axis["name"] for axis in image["axes"]] != list("zyx") or any(
        axis["unit"] not in ("µm", "micrometer") for axis in image["axes"]
    ):
        raise ValueError(f"Expected ZYX in micrometres at {url}")
    dataset = next(d for d in image["datasets"] if d["path"] == level)
    transforms = {t["type"]: t[t["type"]] for t in dataset["coordinateTransformations"]}
    step = np.array(transforms["scale"])
    origin = step * [s.start or 0 for s in region] + transforms.get("translation", [0, 0, 0])
    return root[level][region], step, origin


def local_contrast(image, step):
    smooth = ndimage.gaussian_filter(image.astype(np.float32), 1.0 / step)
    difference = smooth - ndimage.gaussian_filter(smooth, 4.0 / step)
    variance = ndimage.gaussian_filter(difference**2, 5.0 / step)
    return difference / np.sqrt(variance + 0.25 * np.percentile(variance[variance > 0], 35))


def correlation(a, b):
    return np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std())


def linear_part(params):
    return Rotation.from_euler("xyz", params[3:6], degrees=True).as_matrix() * params[6]


def main():
    stores = kidney_stores()
    em, em_step, em_origin = load_region(stores["SBFSEM_G0"], "s5", np.s_[:, :, :])
    ct, ct_step, ct_origin = load_region(stores["resinHiTT"], "s0", np.s_[:, 640:1270, 725:1075])
    fixed = local_contrast(ct, ct_step)
    moving = -local_contrast(em, em_step)  # The two modalities have opposite stain contrast.

    acquired = ndimage.minimum_filter(em > 10, size=(5, 25, 25))
    sample = np.zeros(em.shape, bool)
    sample[2:-2:2, 20:-20:8, 20:-20:8] = True
    indices = np.array(np.where(acquired & sample)).T
    points = (indices * em_step + em_origin)[:, ::-1]
    values = moving[tuple(indices.T)]
    blocks = np.floor(points / [24, 24, 16]).astype(int)
    held_out = (blocks @ [2, 3, 1]) % 5 == 0

    # Initial match from rotating an EM patch against sections in the resin target region.
    pivot = np.array([101.299306, 104.1799972, 27.975])
    initial = np.array([603.85, 698.1, 57.2, 0, 0, 232, 1])
    radius = np.array([7, 7, 7, 12, 12, 8, 0.065])

    def sample_fixed(params, xyz):
        resin_xyz = (xyz - pivot) @ linear_part(params).T + params[:3]
        indices = (resin_xyz[:, ::-1] - ct_origin) / ct_step
        return ndimage.map_coordinates(fixed, indices.T, order=1, prefilter=False)

    def loss(params):
        return -correlation(sample_fixed(params, points[~held_out]), values[~held_out])

    fit = optimize.minimize(loss, initial, method="Powell", bounds=list(zip(initial-radius, initial+radius)),
                            options={"xtol": 0.0001, "ftol": 1e-8})
    if not fit.success:
        raise RuntimeError(fit.message)
    params = fit.x
    matrix = np.eye(4)
    matrix[:3, :3] = linear_part(params)
    matrix[:3, 3] = params[:3] - matrix[:3, :3] @ pivot

    # With the global fit frozen, measure how far the best local match moves
    # in held-out blocks with sufficient acquired tissue and image contrast.
    shifts = []
    for block in np.unique(blocks[held_out], axis=0):
        take = (blocks == block).all(axis=1)
        if take.sum() < 150 or values[take].std() < 0.35:
            continue
        def block_loss(shift):
            trial = params.copy()
            trial[:3] += shift
            return -correlation(sample_fixed(trial, points[take]), values[take])
        local = optimize.minimize(block_loss, np.zeros(3), method="Powell",
                                  bounds=[(-4, 4)] * 3, options={"xtol": 0.02})
        if not local.success:
            raise RuntimeError(local.message)
        shifts.append(float(np.linalg.norm(local.x)))

    report = {
        "source": stores["SBFSEM_G0"], "target": stores["resinHiTT"],
        "method": "Course image-based 3D similarity fit on G0 s5 and resin s0; rotation, translation and isotropic scale.",
        "convention": "Multiply [x, y, z, 1] in EM physical micrometres to obtain resin physical micrometres.",
        "matrix_xyz_um": matrix.tolist(), "fit_ncc": float(-fit.fun),
        "held_out_ncc": float(correlation(sample_fixed(params, points[held_out]), values[held_out])),
        "held_out_blocks_checked": len(shifts), "median_local_shift_um": float(np.median(shifts)),
        "p90_local_shift_um": float(np.percentile(shifts, 90)),
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "g0-to-resin.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
