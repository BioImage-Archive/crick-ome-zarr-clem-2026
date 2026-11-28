# OME-Zarr and repositories for CLEM

A 90-minute, browser-based practical for the 2026 EMBO CLEM course at the Francis Crick Institute. Participants work in pairs with a HeLa cell and a kidney biopsy to explore multiscale images, assess registration and trace an overlay back to its source data.

**[Start the exercises on GitHub Pages](https://bioimage-archive.github.io/crick-ome-zarr-clem-2026/)** · [Tutor notes and timings](session-plan.md) · [Crick workshop](https://github.com/FrancisCrickInstitute/CLEM_image_analysis_workshop)

| Materials | What you can use |
| --- | --- |
| [HeLa registration](hela-registration/) | A two-channel OME-Zarr, landmark residuals, preview and Neuroglancer state |
| [Kidney biopsy registration](kidney-registration/) | Fluorescence and X-ray overview, G0 EM detail, blood-cell mask, course-selected fields and Figure 8 teaching comparison |
| [Source image inventory](s3_links_S-BIAD4355_S-BIAD2606.csv) | Archive filenames and links to individual images and viewers |

## Reproduce the views

From a clone with Python 3.11 or later, use the following commands as needed. The scripts read public remote images, so regeneration needs internet access. Participants can go straight to the published exercises.

| Command | Output |
| --- | --- |
| `uv run register_hela.py --output hela-rebuilt` | Registered HeLa volume, preview, landmark errors and viewer in a new directory |
| `uv run fit_kidney_g0.py` | G0 EM-to-resin transform and local fit measurements |
| `python3 kidney_neuroglancer.py` | Kidney overview and EM detail viewers using the saved transform |
| `uv run kidney_figure8.py` | Teaching reconstruction with seven interactive panel links |
| `uv run kidney_banner.py` | Course-selected kidney field and matching viewer |

The HeLa exercise uses the Krentzel et al. dataset. The kidney exercise uses the Burrell et al. dataset, deposited fluorescence registration and a course-derived G0 EM registration. The Figure 8 teaching comparison uses course-selected fields. [HeLa study S-BIAD4355](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4355) · [Kidney study S-BIAD2606](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2606)

GitHub Pages serves the root of `main`. Edit `index.html` to update the participant exercises.
