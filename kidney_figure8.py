# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.15,<2", "zarr>=3.1,<4", "fsspec[http]>=2025.3", "matplotlib>=3.9,<4"]
# ///
"""Render a Figure 8 teaching reconstruction and seven Neuroglancer panel links.

Run uv run kidney_figure8.py in the course project. Input centres are XYZ in the
650 nm resin reference grid used by the existing viewer. Distances are in µm.
"""
from concurrent.futures import ThreadPoolExecutor
from base64 import b64encode
from copy import deepcopy
from functools import lru_cache
from html import escape
import json
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import map_coordinates
import zarr

from kidney_neuroglancer import OUTPUT, DISPLAY_STEP_UM, calibrated_source, kidney_stores

FOLDER = OUTPUT / "figure-8"
FIELDS = [[988.5, 1054.6, 125.6], [957.7, 1055.1, 124.6]]
OVERVIEW = [946, 1065, FIELDS[0][2]]
NUC = "CD16_side1_H33342-to_resinHiTT_TPS"
CD16 = "CD16_side1_AF647-to_resinHiTT_TPS"
EM = "SBFSEM_G0"
XR = "resinHiTT"
WINDOWS = {NUC: (600, 15000), CD16: (600, 8000), EM: (45, 217), XR: (14000, 60000)}
COLORS = {NUC: np.array([0.13, 0.38, 1.0]), CD16: np.array([1.0, 0.02, 0.11])}
STORES = kidney_stores()
REFERENCE = "https://www.medrxiv.org/content/10.1101/2025.08.29.25334660v1.full#F8"
DEPOSIT = "https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2606"


@lru_cache
def group(key):
    return zarr.open_group(STORES[key], mode="r", zarr_format=2, use_consolidated=False)


def transforms(key, level):
    image = group(key).attrs["multiscales"][0]
    if [a["name"] for a in image["axes"]] != list("zyx") or any(
        a["unit"] not in {"µm", "micrometer", "micron"} for a in image["axes"]
    ):
        raise ValueError(f"Expected ZYX spatial axes in micrometres for {key}")
    return next(d["coordinateTransformations"] for d in image["datasets"] if d["path"] == level)


def plane(key, level, xyz, resin_to_em):
    coords = xyz if key != EM else resin_to_em[:3, :3] @ xyz + resin_to_em[:3, 3:4]
    tx = {t["type"]: np.array(t[t["type"]])[:, None] for t in transforms(key, level)}
    index = (coords[::-1] - tx.get("translation", 0)) / tx["scale"]
    arr = group(key)[level]
    low = np.maximum(np.floor(index.min(axis=1)).astype(int) - 1, 0)
    high = np.minimum(np.ceil(index.max(axis=1)).astype(int) + 2, arr.shape)
    if np.any(high <= low):
        raise ValueError(f"Plane lies outside {key}/{level}")
    crop = arr[tuple(slice(lo, hi) for lo, hi in zip(low, high))]
    values = map_coordinates(crop, index-low[:, None], order=1, mode="constant", output=np.float32)
    return key, values


def read_field(center, width, pixels, overview, resin_to_em, *, rows=None):
    x, y, z = np.array(center) * DISPLAY_STEP_UM
    rows = pixels if rows is None else rows
    step = width / pixels
    xx, yy = np.meshgrid(x + (np.arange(pixels) + 0.5 - pixels/2) * step,
                         y + (np.arange(rows) + 0.5 - rows/2) * step)
    xyz = np.array([xx.ravel(), yy.ravel(), np.full(xx.size, z)])
    sources = [(XR, "s0"), (EM, "s5"), (NUC, "s2"), (CD16, "s2")] if overview else [
        (EM, "s1"), (NUC, "s0"), (CD16, "s0")]
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        jobs = [pool.submit(plane, k, lev, xyz, resin_to_em) for k, lev in sources]
        raw = dict(j.result() for j in jobs)
    data = {k: np.clip((v.reshape(xx.shape)-WINDOWS[k][0])/(WINDOWS[k][1]-WINDOWS[k][0]), 0, 1)
            for k, v in raw.items()}
    base = data[EM]
    if overview:
        base = np.where(raw[EM].reshape(xx.shape) > 0, base, data[XR])
    def composite(background, opacity):
        rgb = np.repeat(background[..., None], 3, axis=2)
        for key in (NUC, CD16):
            alpha = opacity * data[key][..., None]
            rgb = (1-alpha)*rgb + alpha*COLORS[key]
        return np.clip(rgb, 0, 1)
    return composite(np.zeros_like(base), 1), base, composite(base, 0.62)


def panel_state(template, title, pos, mode, width):
    state = deepcopy(template)
    state.update(title=title, position=pos,
                 crossSectionScale=width / (720 * DISPLAY_STEP_UM))
    active = {
        "context": {"Resin HiTT", "G0 EM overview", "Hoechst nuclei", "CD16 AF647"},
        "fluorescence": {"Hoechst nuclei", "CD16 AF647"}, "EM": {"G0 EM 10 nm"},
        "overlay": {"G0 EM 10 nm", "Hoechst nuclei", "CD16 AF647"},
    }[mode]
    for layer in state["layers"]:
        name = layer["name"]
        layer["visible"] = name in active
        if name in {"Hoechst nuclei", "CD16 AF647"}:
            key = NUC if name == "Hoechst nuclei" else CD16
            level = "s2" if mode == "context" else "s0"
            layer["source"] = calibrated_source(STORES[key], level, transforms(key, level))
            layer["opacity"] = 1 if mode == "fluorescence" else 0.62
            color = ", ".join(map(str, COLORS[key]))
            layer["shader"] = "#uicontrol invlerp contrast\nvoid main() { emitRGBA(vec4(" + color + ", contrast())); }"
            layer["shaderControls"]["contrast"]["range"] = WINDOWS[key]
    return state


def panel_url(template, letter, pos, mode, width):
    state = panel_state(template, f"Kidney biopsy · Figure 8 teaching panel {letter}", pos, mode, width)
    return "https://neuroglancer-demo.appspot.com/#!" + quote(json.dumps(state, separators=(",", ":")))


def draw_panel(ax, image, width, letter, bar):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, extent=(0,width,width,0), interpolation="nearest")
    ax.set_axis_off()
    box = dict(facecolor="#15191c", alpha=.85, edgecolor="none", pad=2)
    ax.text(.035,.96,letter, transform=ax.transAxes, va="top", weight="bold", color="white", bbox=box)
    ax.plot([.94*width-bar,.94*width],[.92*width]*2,color="black",linewidth=4.5)
    ax.plot([.94*width-bar,.94*width],[.92*width]*2,color="white",linewidth=2)
    ax.text(.94*width-bar/2,.89*width,f"{bar} µm",ha="center",va="bottom",fontsize=8,color="white",bbox=box)


def main():
    FOLDER.mkdir(exist_ok=True)
    em_to_resin = json.loads((OUTPUT/"g0-to-resin.json").read_text())["matrix_xyz_um"]
    inverse = np.linalg.inv(em_to_resin)
    template = json.loads((OUTPUT/"em-detail/neuroglancer.json").read_text())
    width, detail_width = 200, 18
    context = read_field(OVERVIEW, width, 700, True, inverse)[2]
    fig = plt.figure(figsize=(14, 6.7))
    fig.subplots_adjust(left=.025, right=.985, top=.82, bottom=.15)
    grid = fig.add_gridspec(2, 4, width_ratios=[2, 1, 1, 1], wspace=.055, hspace=.09)
    ax = fig.add_subplot(grid[:,0])
    draw_panel(ax, context, width, "A", 25)
    ax.set_title("Registered tissue", fontsize=12)
    panels = [("A", "Tissue overview", panel_url(template, "A", OVERVIEW, "context", width))]
    for i, pos in enumerate(FIELDS):
        titles = ["Fluorescence", "SBF-SEM", "Overlay"]
        letters = ["BCD", "EFG"][i]
        x, y = (np.array(pos[:2])-OVERVIEW[:2])*DISPLAY_STEP_UM+width/2
        ax.add_patch(Rectangle((x-detail_width/2,y-detail_width/2),detail_width,detail_width,
                               fill=False,edgecolor="#ffda58",linewidth=1.2))
        ax.text(x, y-detail_width/2-2,letters,ha="center",va="bottom",weight="bold",
                color="#ffda58",fontsize=9,bbox=dict(facecolor="black",alpha=.66,pad=1,edgecolor="none"))
        images = read_field(pos, detail_width, 500, False, inverse)
        for j,(letter,title,image) in enumerate(zip(letters,titles,images)):
            panel = fig.add_subplot(grid[i,j+1])
            draw_panel(panel,image,detail_width,letter,3)
            if i == 0:
                panel.set_title(title,fontsize=12)
            mode = ["fluorescence","EM","overlay"][j]
            panels.append((letter,f"Field {i+1} · {title}",panel_url(template,letter,pos,mode,detail_width)))
    fig.text(.025,.935,"Correlating blood cells across imaging scales",fontsize=22,weight="bold")
    fig.text(.026,.881,"Kidney biopsy EM04654   /   Slice 011   /   Glomerulus G0",fontsize=12)
    fig.text(.026,.091,"CD16–AF647 in red   •   Hoechst in blue   •   Boxes mark XY fields. Resin Z is 81.6 µm in A–D and 81.0 µm in E–G.",fontsize=11)
    fig.text(.026,.041,"Teaching reconstruction of Burrell et al., Fig. 8  |  BioImage Archive S-BIAD2606  |  Course-selected fields and G0 registration",fontsize=9,color="#3c4753")
    fig.savefig(FOLDER/"figure-8.png",dpi=190)
    plt.close(fig)
    links = " ".join(f'<a href="{escape(url,quote=True)}">{letter} · {escape(name)}</a>' for letter,name,url in panels)
    # Embed the static figure so instructors can distribute the HTML as a single file.
    png = b64encode((FOLDER/"figure-8.png").read_bytes()).decode("ascii")
    (FOLDER/"index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kidney biopsy · Figure 8 comparison</title><style>main{{max-width:76rem;margin:auto}}img{{max-width:100%;height:auto}}</style><link rel="stylesheet" href="../../assets/course.css">
<header><div class="masthead-inner"><strong>BioImage Archive</strong><a href="../../index.html">Course exercises</a></div></header>
<main class="figure-page"><h1>Explore the Figure 8 reconstruction</h1><img src="data:image/png;base64,{png}" alt="Registered tissue and two marked fields, each shown in fluorescence, EM and overlay.">
<p>Open a panel in Neuroglancer. Compare B with E at the same fluorescence settings. In D and G, toggle CD16 and Hoechst to look for the corresponding cell in EM. Layer 6 reveals the deposited blood-cell mark.</p>
<nav>{links}</nav><p>These course-selected fields use the course G0 registration. The authors’ exact crops and cell identities are unconfirmed. Both fields use the same fluorescence contrast settings. Compare the observed CD16 intensity together with nuclear staining and cell morphology before interpreting it. The detail panels sample EM level s1 on a 36 nm display grid. Neuroglancer streams native EM when inspecting the detail views. Viewer framing varies with window size.</p>
<p>Source images from <a href="{DEPOSIT}">BioImage Archive S-BIAD2606</a>. Panel design follows <a href="{REFERENCE}">Burrell et al., Figure 8</a>.</p></main></html>""")
    print(FOLDER/"index.html")


if __name__ == "__main__":
    main()
