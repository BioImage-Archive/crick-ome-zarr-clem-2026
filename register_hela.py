# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.15,<2", "zarr>=3.1,<4", "fsspec[http]>=2025.3", "pillow>=11,<13"]
# ///
"""Register S-BIAD4355 Airyscan mitochondria to FIB-SEM using S-BSST707 landmarks.

Run with: uv run register_hela.py
Outputs a calibrated two-channel OME-Zarr, a preview and landmark error measurements.
"""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import zarr
from PIL import Image, ImageDraw
from scipy.ndimage import affine_transform
from neuroglancer_link import write_view


LINKS = Path(__file__).with_name("s3_links_S-BIAD4355_S-BIAD2606.csv")
LANDMARK_URL = (
    "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/707/S-BSST707/Files/"
    "EM04468_2_8T_landmarks_4%20local.csv"
)
LM = "lm_mito.ome.zarr.zip"
EM = "MP014_EM04468_2_8T_crop_XZ_rotated.ome.zarr.zip"


def read_level(url, path):
    """Read one pyramid level and its array ZYX -> physical XYZ (µm) matrix."""
    group = zarr.open_group(url, mode="r", zarr_format=2, use_consolidated=False)
    meta = group.attrs["multiscales"][0]
    if [a["name"] for a in meta["axes"]] != ["z", "y", "x"] or any(
        a["unit"] not in ("micron", "micrometer", "µm") for a in meta["axes"]
    ):
        raise ValueError(f"Expected spatial ZYX axes calibrated in micrometres at {url}")
    level = next(d for d in meta["datasets"] if d["path"] == path)
    physical = np.eye(4)
    for t in level["coordinateTransformations"]:
        if t["type"] == "scale":
            physical = np.diag([*t["scale"], 1]) @ physical
        elif t["type"] == "translation":
            physical[:3, 3] += t["translation"]
        else:
            raise ValueError(f"Unsupported transform: {t}")
    return group[path][:], physical[[2, 1, 0, 3]], level["coordinateTransformations"]


def fit_landmarks(data):
    # BigWarp columns are name, active, moving XYZ, fixed XYZ. Both triples are in µm.
    rows = [r for r in csv.reader(io.StringIO(data.decode())) if r and r[1].lower() == "true"]
    points = np.array([r[2:8] for r in rows], dtype=float)
    moving, fixed = points[:, :3], points[:, 3:]
    order = np.random.default_rng(42).permutation(len(rows))
    test, train = np.split(order, [len(rows) // 5])
    design = np.column_stack((moving, np.ones(len(rows))))
    coeff, _, rank, _ = np.linalg.lstsq(design[train], fixed[train], rcond=None)
    if rank != 4 or not len(test):
        raise ValueError("Need non-coplanar training landmarks and separate validation pairs")
    forward = np.eye(4)
    forward[:3] = coeff.T
    before = np.linalg.norm(moving[test] - fixed[test], axis=1)
    after = np.linalg.norm(design[test] @ coeff - fixed[test], axis=1)
    report = {
        "train_count": len(train), "held_out_count": len(test),
        "held_out_mean_before_um": float(before.mean()),
        "held_out_mean_after_um": float(after.mean()),
        "held_out_median_after_um": float(np.median(after)),
        "held_out_landmarks": [
            {"id": rows[i][0], "error_um": float(err)} for i, err in zip(test, after)
        ],
        "moving_xyz_um_to_fixed_xyz_um": forward.tolist(),
    }
    return forward, report


def save_images(folder, em, warped, transforms, report):
    title = "HeLa FIB-SEM and registered MitoTracker"
    root = zarr.open_group(str(folder / "hela.ome.zarr"), mode="w", zarr_format=2)
    arr = root.create_array(
        "0", shape=(2, *em.shape), chunks=(1, 8, 128, 128), dtype="uint16",
        chunk_key_encoding={"name": "v2", "separator": "/"},
    )
    arr[0] = em
    arr[1] = warped
    channel_transforms = [
        {"type": t["type"], t["type"]: [1 if t["type"] == "scale" else 0, *t[t["type"]]]}
        for t in transforms
    ]
    root.attrs["multiscales"] = [{
        "name": title, "version": "0.4",
        "axes": [{"name": "c", "type": "channel"}] + [
            {"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"
        ],
        "datasets": [{"path": "0", "coordinateTransformations": channel_transforms}],
    }]

    # Display windows affect only rendering. Zarr retains the sampled intensities.
    plane = em.shape[0] // 2
    channels, display = [], []
    for volume, label, color in [(em, "FIB-SEM", "FFFFFF"), (warped, "MitoTracker", "FF00FF")]:
        image = volume[plane]
        nonzero = image[image > 0]
        low, high = np.percentile(nonzero, (2, 99.5))
        high = max(high, low + 1)
        channels.append({"label": label, "color": color, "active": True, "window": {
            "min": 0, "start": float(low), "end": float(high), "max": 65535,
        }})
        display.append(np.clip((image.astype(float) - low) / (high - low), 0, 1))
    root.attrs["omero"] = {"id": 1, "name": title, "version": "0.4", "channels": channels,
                           "rdefs": {"model": "color", "defaultZ": plane, "defaultT": 0}}
    root.attrs["registration"] = report
    (folder / "registration.json").write_text(json.dumps(report, indent=2) + "\n")

    gray, signal = display
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    magenta = np.stack([signal, np.zeros_like(signal), signal], axis=-1)
    overlay = rgb * (1 - signal[..., None]) + magenta
    height, width = gray.shape
    panel = Image.new("RGB", (3 * width, height + 34))
    draw = ImageDraw.Draw(panel)
    for i, (data, label) in enumerate(zip((rgb, magenta, overlay),
                                          ("FIB-SEM", "Airyscan MitoTracker", "Registered overlay"))):
        panel.paste(Image.fromarray(np.uint8(data * 255)), (i * width, 34))
        draw.text((i * width + 8, 7), label, fill="white", font_size=17)
    x_spacing = next(t["scale"][2] for t in transforms if t["type"] == "scale")
    bar = round(5 / x_spacing)
    draw.rectangle((7, height + 5, bar + 21, height + 32), fill="black")
    draw.line((14, height + 25, 14 + bar, height + 25), fill="white", width=2)
    draw.text((14, height + 6), "5 µm", fill="white", font_size=13)
    panel.save(folder / "overlay.png")


def save_neuroglancer_view(folder, report, lm_grid, em_grid, em_shape):
    """Link the public source arrays using the same physical-space registration."""
    # One display unit is one EM voxel. The source arrays are ZYX, the view is XYZ.
    spacing = np.linalg.norm(em_grid[:3, :3], axis=0)[::-1]
    dimensions = {axis: [float(step * 1e-6), "m"] for axis, step in zip("xyz", spacing)}
    world_to_view = np.diag([*(1 / spacing), 1])
    # Raw Zarr voxel centres in Neuroglancer lie at index + 0.5. The OME grids
    # used by the registration map integer indices to voxel centres.
    centre = np.eye(4)
    centre[:3, 3] = -0.5
    lm_to_em = np.array(report["moving_xyz_um_to_fixed_xyz_um"])
    sources = [
        ("FIB-SEM", report["fixed"], em_grid, np.eye(4), "emitGrayscale(v);"),
        ("MitoTracker", report["moving"], lm_grid, lm_to_em,
         "emitRGBA(vec4(1.0, 0.0, 1.0, v));"),
    ]
    viewer_channels = json.loads((folder / "hela.ome.zarr" / ".zattrs").read_text())["omero"]["channels"]
    layers = []
    for (name, url, grid, registration, emit), channel in zip(sources, viewer_channels):
        window = channel["window"]
        input_spacing = np.linalg.norm(grid[:3, :3], axis=0)
        input_dims = {f"d{i}": [float(step * 1e-6), "m"] for i, step in enumerate(input_spacing)}
        matrix = world_to_view @ registration @ grid @ centre
        # Neuroglancer applies the input/output spacing ratio itself to the
        # linear part. Translation is already expressed in output voxels.
        matrix[:3, :3] *= spacing[:, None] / input_spacing
        layers.append({
            "type": "image", "name": name, "opacity": 1, "blend": "default",
            "source": {"url": f"zarr://{url}", "transform": {
                "inputDimensions": input_dims, "outputDimensions": dimensions, "matrix": matrix[:3].tolist(),
            }},
            "shader": "#uicontrol invlerp contrast\nvoid main() { float v = contrast(); " + emit + " }",
            "shaderControls": {"contrast": {"range": [window["start"], window["end"]]}},
        })
    middle = np.array(em_shape) // 2
    position = (world_to_view @ em_grid @ [*middle, 1])[:3]
    state = {"dimensions": dimensions, "position": position.tolist(), "layers": layers,
             "layout": "xy", "crossSectionScale": 0.8, "showAxisLines": False,
             "showDefaultAnnotations": False, "title": "HeLa · FIB-SEM and MitoTracker"}
    write_view(folder, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("hela-registration"),
                        help="New directory for the results")
    parser.add_argument("--landmarks", type=Path, help="Local copy of the public BigWarp CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output directory.")
    with LINKS.open(newline="") as f:
        urls = {r["file name"]: r["s3 link"] for r in csv.DictReader(f) if r["Accession"] == "S-BIAD4355"}
    if args.landmarks:
        data = args.landmarks.read_bytes()
    else:
        with urlopen(LANDMARK_URL, timeout=90) as response:
            data = response.read()
    forward, report = fit_landmarks(data)
    lm, lm_grid, _ = read_level(urls[LM], "s0")
    em, em_grid, em_transforms = read_level(urls[EM], "s4")

    # SciPy samples backwards: output EM index -> EM µm -> LM µm -> input LM index.
    backward = np.linalg.solve(lm_grid, np.linalg.solve(forward, em_grid))
    warped = affine_transform(lm, backward[:3, :3], offset=backward[:3, 3],
                              output_shape=em.shape, output=np.uint16, order=1,
                              mode="constant", cval=0, prefilter=False)
    report.update({"study": "S-BIAD4355", "method": "3D affine least squares, linear resampling",
                   "moving": urls[LM] + "/s0", "fixed": urls[EM] + "/s4",
                   "landmarks": LANDMARK_URL, "landmarks_sha256": hashlib.sha256(data).hexdigest(),
                   "seed": 42, "outside_moving_image": 0})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        save_images(result, em, warped, em_transforms, report)
        save_neuroglancer_view(result, report, lm_grid, em_grid, em.shape)
        result.rename(args.output)
    print(f"{args.output} | held-out mean error: {report['held_out_mean_after_um']:.3f} µm")


if __name__ == "__main__":
    main()
