# CAD parts inspection

This Python script checks expected assembly parts in fixed-view photos. It aligns the CAD mask to the photo using the box outline, then checks the photo at each expected location for an installed part or an empty mounting site. The original stencil IDs connect the annotations to the CAD part names.

## Run

Open PowerShell in this folder. Use Python 3.11 and run these commands.

```powershell
python -m pip install -r requirements.txt
python inspect_assembly.py
```

`inspection_data/TestCase2` and `inspection_data/top` contain the original photos (`BG*.png`), CAD renders (`FG_00.png`), stencil masks (`Mask_00_00.bmp`), and part maps (`0000.json`).

## Read the results

Each of the five input photos gets exactly two files under `output/<case>/`. For example, `TestCase2/BG_00.png` produces `BG_00_annotated.jpg` and `BG_00_report.json` in `output/TestCase2/`.

- The annotated photograph uses green for present, dashed red for absent at the expected mounting site, and amber for review.
- Start with `overview` for the counts, then look under `findings`. The report lists empty mounting sites and parts needing a manual check first. It also lists the parts seen at their sites and the parts the CAD view shows too little of to inspect.
- All 32 parts appear once. `photo_label` is the original stencil ID and matches the label on the annotated image wherever a site is drawable. Each entry gives the part name, CAD node ID, visible mask area, and a short observation.
- A `fit_preview` is present for fitted heads. `center_shift_px` gives horizontal and vertical displacement in working-image pixels, with positive values pointing right and down. `size_change_px` gives the fitted width and height minus their expected values. `image_alignment` records how closely the housing outlines lined up.

For a physical position or size check, calibrate the camera against known fixture points, fit the visible feature edges, and compare the resulting measurements with the drawing tolerances. Raised features need the correct measurement plane, and depth checks may need a second view. The supplied data supports a pixel preview.
