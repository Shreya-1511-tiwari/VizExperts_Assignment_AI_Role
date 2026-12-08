# CAD Part Inspection

**Can a photo tell us which assembly parts are missing?** In TestCase2, the CAD shows four bolts on the front plate. The photo shows two installed bolts and two empty mounting holes. This Python tool aligns the two views and marks what it finds.

![TestCase2 inspection showing two installed bolts and two empty mounting sites](output/TestCase2/BG_00_annotated.jpg)

[Open the matching JSON report](output/TestCase2/BG_00_report.json)

## Quick start

Open PowerShell in `final_code` with Python 3.11 installed.

```powershell
python -m pip install -r requirements.txt
python inspect_assembly.py
```

The script runs all **five input photos** and writes **one annotated JPG and one JSON report per photo** under `output/<case>/`. The original inputs are in [TestCase2](inspection_data/TestCase2/) and [top](inspection_data/top/).

## How it works

1. **Find the expected parts.** The CAD render (`FG_00.png`) shows the expected assembly. The stencil mask (`Mask_00_00.bmp`) labels the visible parts, and `0000.json` maps those labels to names.
2. **Line up the views.** The code uses the box outline to align the CAD mask with each real photo (`BG*.png`).
3. **Check each site.** The code looks for photo evidence of an installed part or an empty mounting site, then marks the result using the original stencil ID.

## Read the output

| Output | Where to look |
| --- | --- |
| **Annotated JPG** | Green means present, dashed red marks an empty mounting site, and amber means manual review. |
| **JSON report** | Start with `overview` for the counts. Under `findings`, empty sites and manual checks come first, followed by parts seen at their sites and parts the view couldn’t show clearly. |

All **32 parts** appear once in the report. Each entry gives the part name, CAD node ID, visible mask area, and a short observation. Use `photo_label` to match the original stencil ID to the number drawn on the image wherever the site can be annotated.

## Position and size preview

For fitted bolt heads, `fit_preview` shows a center shift and a width and height difference in working-image pixels. Positive center shifts point right and down. `image_alignment` records how closely the housing outlines lined up.

A physical pass/fail check would calibrate the camera against known fixture points, fit the visible feature edges, and compare the measurements with drawing tolerances. Raised features require the correct measurement plane, and depth checks may need a second view.
