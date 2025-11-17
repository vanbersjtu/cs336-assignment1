#!/usr/bin/env python3
"""
Minimal HTML layout issue detector (no browser):
- Parses inline styles to extract absolutely positioned boxes (left/top/width/height)
- Reports overlaps and overflows relative to a 1280x720 canvas
- Also flags selfOverflow when width/height are negative or missing

Outputs layout_report.json with keys: overflow, overlap, selfOverflow
"""
import argparse, json, re, pathlib

CANVAS_W, CANVAS_H = 1280, 720

STYLE_BOX_RE = re.compile(r"position\s*:\s*absolute[^\"]*", re.I)
DECL_RE = re.compile(r"([a-zA-Z\-]+)\s*:\s*([^;]+)")


def parse_boxes(html: str):
    boxes = []  # list of dict(left, top, width, height)
    # very simple extraction: find style="..." blocks and parse declarations
    for m in re.finditer(r"style=\"(.*?)\"", html, re.I | re.S):
        style = m.group(1)
        if not STYLE_BOX_RE.search(style):
            continue
        decls = {k.strip().lower(): v.strip() for k, v in DECL_RE.findall(style)}
        def to_px(val: str):
            if val is None:
                return None
            v = val.strip().lower()
            if v.endswith("px"): v = v[:-2]
            try:
                return float(v)
            except Exception:
                return None
        left = to_px(decls.get("left"))
        top = to_px(decls.get("top"))
        width = to_px(decls.get("width"))
        height = to_px(decls.get("height"))
        boxes.append({"left": left, "top": top, "width": width, "height": height})
    return boxes


def rect_overlaps(a, b):
    if None in (a["left"], a["top"], a["width"], a["height"], b["left"], b["top"], b["width"], b["height"]):
        return False
    ax1, ay1 = a["left"], a["top"]
    ax2, ay2 = ax1 + a["width"], ay1 + a["height"]
    bx1, by1 = b["left"], b["top"]
    bx2, by2 = bx1 + b["width"], by1 + b["height"]
    if ax1 >= bx2 or bx1 >= ax2: return False
    if ay1 >= by2 or by1 >= ay2: return False
    return True


def detect(html: str):
    boxes = parse_boxes(html)
    overflow = []
    self_over = []
    overlap = []

    for i, b in enumerate(boxes):
        # self overflow: invalid sizes
        if b["width"] is None or b["height"] is None or b["width"] <= 0 or b["height"] <= 0:
            self_over.append({"index": i, "reason": "invalid_size", "box": b})
            continue
        if b["left"] is None or b["top"] is None:
            self_over.append({"index": i, "reason": "missing_pos", "box": b})
            continue
        # canvas overflow
        if b["left"] < 0 or b["top"] < 0 or (b["left"] + b["width"]) > CANVAS_W or (b["top"] + b["height"]) > CANVAS_H:
            overflow.append({"index": i, "box": b})

    # pairwise overlaps
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if rect_overlaps(boxes[i], boxes[j]):
                overlap.append({"pair": [i, j]})

    return {"overflow": overflow, "overlap": overlap, "selfOverflow": self_over, "numBoxes": len(boxes)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Path to HTML file")
    args = ap.parse_args()
    html = pathlib.Path(args.file).read_text(encoding="utf-8")
    rep = detect(html)
    pathlib.Path("layout_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


