"""Build overview and EM detail views for kidney biopsy EM04654, slice 011.

Run python3 kidney_neuroglancer.py to regenerate both shareable Neuroglancer links.
"""

import csv
import json
from copy import deepcopy
from pathlib import Path
from urllib.request import urlopen

from neuroglancer_link import write_view


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "kidney-registration"
PREFIX = "EM04654_slice011_"
DISPLAY_STEP_UM = 0.65
DIMS = {axis: [DISPLAY_STEP_UM * 1e-6, "m"] for axis in "xyz"}
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
CONTRAST = "#uicontrol invlerp contrast\n"


def kidney_stores():
    with (PROJECT / "s3_links_S-BIAD4355_S-BIAD2606.csv").open(newline="") as f:
        return {
            r["file name"].removeprefix(PREFIX).removesuffix(".ome.zarr.zip"): r["s3 link"]
            for r in csv.DictReader(f)
            if r["Accession"] == "S-BIAD2606" and r["file name"].startswith(PREFIX)
        }


def levels(url):
    with urlopen(url + "/.zattrs", timeout=30) as response:
        image = json.load(response)["multiscales"][0]
    axes = image["axes"]
    if [a["name"] for a in axes] != list("zyx") or any(
        a["unit"] not in {"µm", "micron", "micrometer"} for a in axes
    ):
        raise ValueError(f"Unexpected coordinate system at {url}")
    return {dataset["path"]: dataset["coordinateTransformations"] for dataset in image["datasets"]}


def calibrated_source(url, path, transforms, registration=IDENTITY):
    # Open the array directly to supply calibrated dimensions for these exports.
    scale, translation = transforms
    steps, origin = scale["scale"], translation["translation"]
    input_dims = {f"d{i}": [step * 1e-6, "m"] for i, step in enumerate(steps)}
    # OME translations locate voxel centres. Neuroglancer indexes from the
    # corner and applies the ratio of input/output spacing to the linear part.
    corner_xyz = [origin[i] - 0.5 * steps[i] for i in (2, 1, 0)]
    matrix = []
    for row in registration[:3]:
        shift_um = row[3] + sum(row[i] * corner_xyz[i] for i in range(3))
        matrix.append([row[2], row[1], row[0], shift_um / DISPLAY_STEP_UM])
    return {"url": "zarr://" + url + "/" + path, "transform": {
        "inputDimensions": input_dims, "outputDimensions": DIMS, "matrix": matrix,
    }}


def main():
    stores = kidney_stores()
    layers = []
    for name, suffix, window, color, opacity in [
        ("Resin HiTT", "resinHiTT", [14000, 60000], None, 1),
        ("Hoechst nuclei", "CD16_side1_H33342-to_resinHiTT_TPS", [650, 8000], "0.20, 0.65, 1.0", 0.6),
        ("CD16 AF647", "CD16_side1_AF647-to_resinHiTT_TPS", [600, 4300], "1.0, 0.0, 0.30", 0.95),
    ]:
        url = stores[suffix]
        source = calibrated_source(url, "s2", levels(url)["s2"]) if color else "zarr://" + url
        emit = f"emitRGBA(vec4({color}, contrast()));" if color else "emitGrayscale(contrast());"
        layers.append({"type": "image", "name": name, "source": source, "opacity": opacity,
                       "shader": CONTRAST + "void main() { " + emit + " }",
                       "shaderControls": {"contrast": {"range": window}}})

    registration = json.loads((OUTPUT / "g0-to-resin.json").read_text())["matrix_xyz_um"]
    url = stores["SBFSEM_G0"]
    datasets = levels(url)
    # The unacquired tiles in this EM mosaic contain zeroes. Keep them transparent.
    shader = CONTRAST + "void main() { if (toNormalized(getDataValue()) <= 0.0) discard; emitGrayscale(contrast()); }"
    em_layers = []
    for level, name in [("s5", "G0 EM overview"), ("s0", "G0 EM 10 nm")]:
        em_layers.append({
            "type": "image", "name": name, "visible": False, "opacity": 1,
            "source": calibrated_source(url, level, datasets[level], registration),
            "shader": shader, "shaderControls": {"contrast": {"range": [45, 217]}},
        })
    # Keep fluorescence above opaque EM so CD16 can be compared directly with the mask.
    layers[1:1] = em_layers
    mask_url = stores["SBFSEM_G0_blood_cells_mask"]
    mask_levels = levels(mask_url)
    # The source stores a grayscale mask: 71 is background, 255 is foreground,
    # and intermediate values occur at edges. Map the range to alpha.
    layers.append({
        "type": "image", "name": "G0 blood-cell mask", "visible": False, "opacity": 0.55,
        "source": calibrated_source(mask_url, "s2", mask_levels["s2"], registration),
        "shader": "#uicontrol invlerp coverage\nvoid main() { emitRGBA(vec4(0.1, 1.0, 0.35, coverage())); }",
        "shaderControls": {"coverage": {"range": [71, 255]}},
    })
    # Both presets open on a deposited G0 annotation with nearby CD16 fluorescence.
    overview = {"title": "Kidney biopsy EM04654 · slice 011 · G0", "dimensions": DIMS,
                "position": [988.5, 1054.6, 125.6], "crossSectionScale": 0.60, "layout": "xy",
                "showAxisLines": False, "showDefaultAnnotations": False, "layers": layers}
    print(write_view(OUTPUT, overview))
    detail = deepcopy(overview)
    detail["crossSectionScale"] = 0.025
    for layer in detail["layers"]:
        layer["visible"] = layer["name"] in {"Resin HiTT", "G0 EM 10 nm"}
        if layer["name"] == "CD16 AF647":
            layer["opacity"] = 0.45
        if layer["name"] == "G0 blood-cell mask":
            layer["source"] = calibrated_source(mask_url, "s0", mask_levels["s0"], registration)
    print(write_view(OUTPUT / "em-detail", detail))


if __name__ == "__main__":
    main()
