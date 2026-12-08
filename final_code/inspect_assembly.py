"""Fixed-view CAD-to-photograph inspection. All geometry is in working-image pixels."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

COLORS = {"present": (65, 200, 72), "absent_at_site": (40, 45, 245),
          "review": (0, 175, 255), "uninspectable": (145, 145, 145)}

FINDING_GROUPS = {
    "absent_at_site": "missing_from_mount",
    "review": "needs_manual_check",
    "present": "seen_at_mount",
    "uninspectable": "insufficient_view",
}

def read(path, flags=cv.IMREAD_COLOR):
    img = cv.imread(str(path), flags)
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    return img


def transform(points, matrix):
    return cv.transform(points.astype(np.float32).reshape(1, -1, 2), matrix)[0]


def outline(mask):
    curves, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return max(curves, key=cv.contourArea).reshape(-1, 2) if curves else np.empty((0, 2))


def field(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (3, 3), 0.7)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    edge = cv.Canny(smooth, 18, 48, L2gradient=True) > 0
    return gray, edge, dx, dy


def normal_matches(curve, features, radius):
    """Find the nearest locally parallel photo edge along each contour normal."""
    _, edge, dx, dy = features
    delta = np.roll(curve, -2, axis=-2) - np.roll(curve, 2, axis=-2)
    normal = np.stack((-delta[..., 1], delta[..., 0]), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    offsets = np.arange(-radius, radius + 1)
    samples = np.rint(curve[..., None, :] + normal[..., None, :] * offsets[:, None]).astype(np.int32)
    x, y = samples[..., 0], samples[..., 1]
    h, w = edge.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    gx, gy = dx[y, x], dy[y, x]
    parallel = abs(gx * normal[..., 0, None] + gy * normal[..., 1, None])
    valid &= edge[y, x] & (parallel >= 0.72 * np.hypot(gx, gy))
    cost = np.where(valid, abs(offsets), 1000)
    best = cost.argmin(axis=-1)
    nearest = np.take_along_axis(samples, best[..., None, None], axis=-2).squeeze(-2)
    return nearest.astype(np.float32), cost.min(axis=-1)


def register(curve, features):
    # Fit with alternating perimeter segments and check the withheld segments.
    points = curve.astype(np.float32)
    fit = (np.arange(len(points)) // 25) % 2 == 0
    matrix = np.eye(2, 3, dtype=np.float32)
    for radius in (12, 7, 4):
        real, error = normal_matches(transform(points, matrix), features, radius)
        usable = fit & (error <= radius)
        if usable.sum() < 15:
            break
        candidate, _ = cv.estimateAffinePartial2D(points[usable], real[usable],
                                                  method=cv.RANSAC, ransacReprojThreshold=3)
        if candidate is None or np.max(np.linalg.norm(transform(points, candidate)-points, axis=1)) > 30:
            break
        matrix = candidate
    _, error = normal_matches(transform(points, matrix), features, 5)
    check = error[~fit]
    support = float(np.mean(check <= 4)) if len(check) else 0.
    return matrix, support


def footprint(curve):
    x, y, w, h = cv.boundingRect(curve.astype(np.float32))
    return np.array([x+(w-1)/2, y+(h-1)/2]), w, h


def measure_head(expected, fitted):
    # Keep fractional coordinates from the fitted curves in the output.
    expected_min, expected_max = expected.min(axis=0), expected.max(axis=0)
    fitted_min, fitted_max = fitted.min(axis=0), fitted.max(axis=0)
    expected_center = (expected_min + expected_max) / 2
    fitted_center = (fitted_min + fitted_max) / 2
    expected_size = expected_max - expected_min
    fitted_size = fitted_max - fitted_min
    shift = fitted_center - expected_center
    size_delta = fitted_size - expected_size
    return {
        "center_shift_px": {"x": round(float(shift[0]), 2), "y": round(float(shift[1]), 2)},
        "size_change_px": {
            "width": round(float(size_delta[0]), 2),
            "height": round(float(size_delta[1]), 2),
        },
    }


def fastener_scores(curve, features):
    center, w, h = footprint(curve)
    # Compete a CAD-sized head with a smaller exposed bore. Allow slight local parallax.
    angles = np.linspace(0, 2*np.pi, 100, endpoint=False)
    ellipse = np.column_stack((np.cos(angles)*w/2, np.sin(angles)*h/2))
    shifts = np.linspace(-0.13, 0.13, 5) * min(w, h)
    def search(template, scales):
        displacement = np.array(np.meshgrid(shifts, shifts)).reshape(2, -1).T
        best_score, best_curve = -1., None
        for scale in scales:
            candidates = (center + displacement[:, None] + scale * template).astype(np.float32)
            _, distance = normal_matches(candidates, features, 3)
            scores = np.maximum(0, 1-distance/3.5).mean(axis=1)
            best = scores.argmax()
            if scores[best] > best_score:
                best_score, best_curve = float(scores[best]), candidates[best]
        return best_score, best_curve
    head, hc = search(curve-center, (0.92, 1., 1.08))
    hole, bc = search(ellipse, (0.57, 0.65, 0.73))
    return head, hole, hc, bc


def reference_similarity(gray, ref, region):
    # Masked zero-mean correlation keeps surrounding hardware out of the comparison.
    y, x = region
    if len(x) < 24:
        return 0.
    a = ref[y, x].astype(float)
    a -= a.mean()
    if a.std() < 3:
        return 0.
    best = 0.
    for oy in range(-2, 3):
        for ox in range(-2, 3):
            b = gray[(y+oy).clip(0, gray.shape[0]-1), (x+ox).clip(0, gray.shape[1]-1)].astype(float)
            b -= b.mean()
            best = max(best, float(a@b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-8)))
    return best


def load_case(args):
    def source(option, standard, pattern):
        if option:
            return Path(option)
        original = args.case/standard
        if original.exists():
            return original
        matches = list(args.case.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one {pattern} in {args.case}, found {len(matches)}")
        return matches[0]
    cad = read(source(args.cad, "FG_00.png", "*_CAD.png"))
    raw = read(source(args.mask, "Mask_00_00.bmp", "*_Mask.png"), cv.IMREAD_UNCHANGED)
    ids = raw if raw.ndim == 2 else raw[:, :, 2]
    if ids.shape != cad.shape[:2]:
        raise ValueError("CAD and stencil dimensions differ")
    mapping = json.loads(source(args.mapping, "0000.json", "*_PartNamesToPixelMap.json").read_text(encoding="utf-8-sig"))
    if isinstance(mapping, dict) and len(mapping) == 1 and isinstance(next(iter(mapping.values())), list):
        mapping = next(iter(mapping.values()))
    if isinstance(mapping, dict):
        mapping = [{"Name": k, "StencilValue": v} for k, v in mapping.items()]
    parts = {int(row["StencilValue"]): row["Name"] for row in mapping}
    node_ids = {int(row["StencilValue"]): row.get("NodeId") for row in mapping}
    if len(mapping) != len(parts) or 0 in parts or set(np.unique(ids))-set(parts)-{0}:
        raise ValueError("Duplicate IDs, reserved background ID, or unmapped stencil values")
    counts = dict(zip(*np.unique(ids, return_counts=True)))
    size = (min(args.width, cad.shape[1]), round(min(args.width/cad.shape[1], 1)*cad.shape[0]))
    ids = cv.resize(ids, size, interpolation=cv.INTER_NEAREST)
    anchor_ids = [i for i, name in parts.items() if name.lower() == "box"]
    anchor = outline(ids == (args.anchor or (anchor_ids or [max(parts, key=lambda i: counts.get(i, 0))])[0]))
    if len(anchor) < 100:
        raise ValueError("Registration anchor needs a visible structural outline")
    return parts, node_ids, counts, ids, anchor


def inspect(args):
    parts, node_ids, counts, ids, anchor = load_case(args)
    h, w = ids.shape
    def load_photo(path):
        photo = read(path)
        if abs(photo.shape[1]/photo.shape[0] / (w/h)-1) > .01:
            raise ValueError("Photo and CAD must share the fixed-view framing and aspect ratio")
        return cv.resize(photo, (w, h), interpolation=cv.INTER_AREA)
    inputs = args.photos or sorted(args.case.glob("BG*.png")) or sorted(args.case.glob("*_Real.jpeg"))
    if not inputs:
        raise ValueError("No real photographs found")
    if len({path.stem.casefold() for path in inputs}) != len(inputs):
        raise ValueError("Photo filenames in one output folder must have distinct stems")
    ref = None
    if args.reference:
        if not args.reference_ids:
            raise ValueError("Supply manually verified --reference-ids with --reference")
        rf = field(load_photo(args.reference))
        rm, rs = register(anchor, rf)
        if rs < .55:
            raise ValueError("Reference image registration failed")
        ref = cv.warpAffine(rf[0], rm, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    templates = []
    for part_id, name in parts.items():
        region = ids == part_id
        contour = outline(region)
        # Score photometry only in the dominant connected outline. Stray CAD
        # stencil pixels elsewhere in the assembly must not vote for this site.
        if len(contour) >= 3:
            x, y, rw, rh = cv.boundingRect(contour)
            cropped = region[y:y+rh, x:x+rw].astype(np.uint8)
            filled = np.zeros_like(cropped)
            cv.drawContours(filled, [contour-[x,y]], -1, 1, cv.FILLED)
            yy, xx = np.nonzero(filled & cropped)
            coords = (yy+y, xx+x)
        else:
            coords = (np.empty(0,dtype=int), np.empty(0,dtype=int))
        templates.append((part_id, name, contour, coords))
    for path in inputs:
        start = time.perf_counter()
        photo = load_photo(path)
        features = field(photo)
        matrix, support = register(anchor, features)
        aligned = cv.warpAffine(features[0], matrix, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        real_view = photo.copy()
        findings = {group: [] for group in FINDING_GROUPS.values()}
        # Cache source pixel counts, discard isolated stencil noise for geometry.
        for i, name, contour, region in templates:
            count = int(counts.get(i, 0))
            status, reason = "uninspectable", "No visible CAD pixels" if not count else "Too little resolved geometry"
            reference_score = None
            measurement = None
            observed = None
            if len(contour) >= 5:
                projected = transform(contour, matrix)
                center, bw, bh = footprint(projected)
                size = min(bw, bh)
                compact = cv.contourArea(projected)/max(bw*bh, 1)
                resolved = size >= 8 and len(region[0]) >= 32
                head = ("bolt" in name.lower() or "nut" in name.lower()) and min(bw,bh)/max(bw,bh) >= .58 and compact >= .52
                washer = "washer" in name.lower()
                if resolved and support < .55:
                    status, reason = "review", "Housing registration failed"
                elif resolved:
                    status, reason = "review", "Insufficient independent photo evidence"
                    if ref is not None and i in args.reference_ids and path.resolve() != args.reference.resolve():
                        similarity = reference_similarity(aligned, ref, region)
                        reference_score = round(similarity, 3)
                        if similarity >= .82:
                            status, reason = "present", "Verified real reference appearance"
                    if status == "review" and head:
                        hs, bs, hc, bc = fastener_scores(projected, features)
                        values = aligned[region]
                        spread = float(np.percentile(values, 95)-np.percentile(values, 5))
                        if bs >= .50 and bs-hs >= .12:
                            status, reason, observed = "absent_at_site", "Smaller circular bore at mounting site", bc
                        elif hs >= .45 and hs-bs >= .035 and spread >= 12:
                            status, reason, observed = "present", "CAD-sized head boundary", hc
                            measurement = measure_head(projected, hc)
                        elif reference_score is not None and reference_score < .35 and spread <= 5:
                            status, reason = "absent_at_site", "Uniform exposed surface across verified head site"
                    elif status == "review" and (washer or any(token in name.lower() for token in ("box", "plate", "cover"))):
                        _, err = normal_matches(projected, features, 4)
                        coverage = float(np.mean(err <= 3))
                        if coverage >= (.65 if washer else .60):
                            status, reason = "present", "External perimeter supported by photo edges"
                        elif washer and reference_score is not None and reference_score < .35 and np.std(aligned[region]) < 2:
                            status, reason = "absent_at_site", "Uniform exposed surface across verified washer site"
                if resolved:
                    if status == "absent_at_site" and observed is not None:
                        cv.polylines(real_view, [np.rint(observed).astype(np.int32)], True, COLORS[status], 1, cv.LINE_AA)
                    boundary = observed if status == "present" and observed is not None else projected
                    draw(real_view, boundary, i, status)
            finding = {
                "photo_label": i,
                "part_name": name,
                "observation": reason,
                "cad_node_id": node_ids[i],
                "visible_mask_area_px": count,
            }
            if measurement is not None:
                finding["fit_preview"] = measurement
            findings[FINDING_GROUPS[status]].append(finding)
        process_ms = round(1000*(time.perf_counter()-start), 1)
        args.out.mkdir(parents=True, exist_ok=True)
        image_path = args.out / f"{path.stem}_annotated.jpg"
        report_path = args.out / f"{path.stem}_report.json"
        if not cv.imwrite(str(image_path), real_view):
            raise OSError(f"Cannot write {image_path}")
        report = {
            "source_photo": path.name,
            "marked_photo": image_path.name,
            "overview": {"parts_in_design": len(parts), **{group: len(items) for group, items in findings.items()}},
            "findings": findings,
            "image_alignment": {
                "working_size_px": {"width": w, "height": h},
                "outline_agreement": round(support, 3),
            },
        }
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(path.name, report["overview"], f"registration={support:.2f}, {process_ms} ms")


def draw(view, curve, part, status):
    p = np.rint(curve).astype(np.int32)
    color = COLORS[status]
    if status == "absent_at_site":
        for k in range(0, len(p), 12):
            cv.polylines(view, [p[k:k+7]], False, color, 2, cv.LINE_AA)
    else:
        cv.polylines(view, [p], True, color, 2, cv.LINE_AA)
    x, y, _, _ = cv.boundingRect(p)
    cv.putText(view, str(part), (x,max(14,y-3)), cv.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3,cv.LINE_AA)
    cv.putText(view, str(part), (x,max(14,y-3)), cv.FONT_HERSHEY_SIMPLEX,.48,color,1,cv.LINE_AA)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--photos", type=Path, nargs="+")
    for opt in ("cad", "mask", "mapping", "reference"):
        parser.add_argument("--"+opt, type=Path)
    parser.add_argument("--reference-ids", type=int, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--anchor", type=int, help="Structural stencil ID used for registration")
    if argv:
        inspect(parser.parse_args(argv))
        return

    project = Path(__file__).resolve().parent
    data = project / "inspection_data"
    results = project / "output"
    top_reference = data / "top" / "BG_00.png"
    # These IDs identify manually verified front fasteners and washers in the
    # bundled top-view reference.
    demo_cases = [
        ("TestCase2", []),
        ("top", ["--reference", str(top_reference), "--reference-ids",
                 "6", "7", "8", "9", "10", "22", "23", "24", "25", "26"]),
    ]
    print(f"Running bundled inspection cases. Results will be saved to {results}")
    for case, options in demo_cases:
        print(f"Inspecting {case}")
        inspect(parser.parse_args([str(data / case), "--out", str(results / case), *options]))


if __name__ == "__main__":
    main(sys.argv[1:])
