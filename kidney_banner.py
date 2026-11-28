# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.15,<2", "zarr>=3.1,<4", "fsspec[http]>=2025.3", "matplotlib>=3.9,<4"]
# ///
"""Render a banner-format field from S-BIAD2606 and save its Neuroglancer view.

Run uv run kidney_banner.py. The centre is in the resin reference grid at
0.65 µm per voxel. This course-selected field uses the course G0 registration.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from kidney_figure8 import OUTPUT, panel_state, read_field
from neuroglancer_link import write_view


def main():
    center = [971.5, 1054.6, 125.6]
    width_um = 36
    columns, rows = 1200, 747
    folder = OUTPUT / "workshop-field"
    folder.mkdir(exist_ok=True)
    registration = json.loads((OUTPUT / "g0-to-resin.json").read_text())
    inverse = np.linalg.inv(registration["matrix_xyz_um"])
    _, _, overlay = read_field(center, width_um, columns, False, inverse, rows=rows)
    plt.imsave(folder / "overlay.png", overlay, metadata={
        "Description": "EM04654 slice 011 G0, 36 × 22.41 µm; Hoechst (blue), CD16–AF647 (red), SBF-SEM (grey)."
    })
    template = json.loads((OUTPUT / "em-detail/neuroglancer.json").read_text())
    state = panel_state(template, "Kidney biopsy · G0 workshop field", center, "overlay", width_um)
    write_view(folder, state)
    print(folder / "neuroglancer.html")


if __name__ == "__main__":
    main()
