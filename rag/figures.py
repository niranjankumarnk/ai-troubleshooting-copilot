"""Find figures in a PDF page and the captions that name them.

`page.get_images()` only sees embedded raster XObjects. Most service-manual
diagrams are *vector* line art -- schematics, exploded views, wiring diagrams --
which have no XObject at all and are therefore invisible to it. Measured on the
GE Dash service manual: 13 pages carry raster images, but 63 pages carry heavy
vector drawing. Those 63 were being dropped entirely.

This module instead:
  1. collects both raster image rectangles and vector drawing rectangles,
  2. merges them into figure regions,
  3. renders each region from the page (so encoding no longer matters),
  4. binds the nearby "Figure 3-2: ..." caption to the region.

The caption is the valuable part: embedding it makes a figure retrievable by
name rather than only as an attachment to whatever text shared its page.
"""

import os
import re

import fitz

# A figure region must be at least this many points on a side (72pt = 1 inch).
MIN_SIDE = 55
MIN_AREA = 9000
# Drawing ops thinner than this are rules, underlines and table borders.
MIN_STROKE_SIDE = 12
# A vector region needs at least this many drawing ops to count as artwork
# rather than a box, table border or header rule.
MIN_DRAW_OPS = 8
# Regions this close together are treated as one figure.
MERGE_GAP = 18
# Ignore anything covering most of the page: page frames and background boxes.
MAX_PAGE_FRACTION = 0.80

# Labels use ASCII hyphens, en dashes and em dashes interchangeably
# ("ILLUSTRATION 1-1", "ILLUSTRATION 1–1"), so all three must be part of the
# label and of the separator before the description.
CAPTION_PATTERN = re.compile(
    r"^\s*((figure|fig\.?|table|exhibit|diagram|illustration|photo)\s*"
    r"[\dA-Z][\w.‐-―\-]*(?:\s*[‐-―\-]\s*[\w]+)*)"
    r"\s*[:.‐-―\-]?\s*(.*)",
    re.IGNORECASE,
)

# A description must contain real words; "–1" is part of the label, not a caption.
_MIN_CAPTION_LETTERS = 3


def _is_description(text):
    return len(re.findall(r"[A-Za-z]", text)) >= _MIN_CAPTION_LETTERS
# How far below (or above) a region to look for its caption, in points.
CAPTION_BELOW = 90
CAPTION_ABOVE = 40


def _usable(rect, page_area):
    if rect.is_empty or rect.is_infinite:
        return False
    if rect.width < MIN_SIDE or rect.height < MIN_SIDE:
        return False
    if rect.get_area() < MIN_AREA:
        return False
    return rect.get_area() <= page_area * MAX_PAGE_FRACTION


def _merge(rects, gap=MERGE_GAP):
    """Union rectangles that touch or nearly touch, repeatedly until stable."""
    boxes = list(rects)
    changed = True
    while changed:
        changed = False
        merged = []
        while boxes:
            current = boxes.pop()
            grown = fitz.Rect(current)
            grown = fitz.Rect(grown.x0 - gap, grown.y0 - gap,
                              grown.x1 + gap, grown.y1 + gap)
            keep = []
            for other in boxes:
                if grown.intersects(other):
                    current = current | other  # union
                    grown = fitz.Rect(current.x0 - gap, current.y0 - gap,
                                      current.x1 + gap, current.y1 + gap)
                    changed = True
                else:
                    keep.append(other)
            boxes = keep
            merged.append(current)
        boxes = merged
    return boxes


def detect_regions(page):
    """Return figure rectangles on a page, raster and vector alike.

    Vector regions are kept only if they contain enough drawing operations to be
    real artwork. Without that test, table borders, boxed warnings and header
    rules all register as "figures" -- they cover a large area with two or three
    strokes, whereas a schematic packs dozens into the same space.
    """
    page_area = abs(page.rect.get_area()) or 1.0
    raster = []

    # Raster images, via their placement rectangle on the page.
    for image in page.get_images(full=True):
        try:
            for rect in page.get_image_rects(image[0]):
                raster.append(fitz.Rect(rect))
        except Exception:  # noqa: BLE001 - malformed xref
            continue

    # Vector artwork. Individual ops are strokes; the figure is their cluster.
    strokes = []
    for drawing in page.get_drawings():
        rect = fitz.Rect(drawing["rect"])
        if rect.is_empty or rect.is_infinite:
            continue
        if rect.get_area() > page_area * MAX_PAGE_FRACTION:
            continue  # page border
        if rect.width < MIN_STROKE_SIDE and rect.height < MIN_STROKE_SIDE:
            continue  # dot or tick
        strokes.append(rect)

    vector_regions = []
    for region in _merge(strokes):
        density = sum(1 for stroke in strokes if region.contains(stroke))
        if density >= MIN_DRAW_OPS:
            vector_regions.append(region)

    regions = _merge(raster + vector_regions)
    return [r for r in regions if _usable(r, page_area)]


def _text_blocks(page):
    blocks = []
    for block in page.get_text("blocks"):
        if len(block) >= 5 and str(block[4]).strip():
            blocks.append((fitz.Rect(block[:4]), " ".join(str(block[4]).split())))
    return blocks


def _is_running_header(text):
    """Page furniture: folios, running heads, part numbers."""
    stripped = text.strip()
    if len(stripped) < 6 or stripped.replace("-", "").replace(" ", "").isdigit():
        return True
    return bool(re.match(r"^(page\s*\d|\d+\s*[-–]\s*\d+\s*$)", stripped, re.IGNORECASE))


def _nearby(region, blocks):
    """Blocks above/below the region that horizontally overlap it, nearest first."""
    below, above = [], []
    for rect, text in blocks:
        if min(rect.x1, region.x1) - max(rect.x0, region.x0) <= 0:
            continue
        if rect.y0 >= region.y1:
            distance = rect.y0 - region.y1
            if distance <= CAPTION_BELOW:
                below.append((distance, text))
        elif rect.y1 <= region.y0:
            distance = region.y0 - rect.y1
            if distance <= CAPTION_ABOVE:
                above.append((distance, text))
    below.sort()
    above.sort()
    return below, above


def find_caption(region, blocks):
    """Find the caption naming a region.

    Manuals split captions across blocks: the descriptive line often sits closer
    to the artwork than its own "ILLUSTRATION 1-1" label. Taking whichever block
    matched the label pattern therefore yielded bare numbers with no words in
    them -- useless to embed. So the label and the nearest descriptive line are
    combined.

    If no labelled caption exists at all, this returns None rather than guessing.
    An earlier version fell back to the nearest text, which attached warnings and
    body paragraphs to figures as though they were captions.
    """
    for side in _nearby(region, blocks):
        label = description = None
        for _, text in side:
            match = CAPTION_PATTERN.match(text)
            if match and label is None:
                label = " ".join(match.group(1).split())
                body = match.group(3).strip()
                if _is_description(body):
                    description = body
            elif (not match and description is None
                  and not _is_running_header(text) and _is_description(text)):
                description = text.strip()
            if label and description:
                break

        if label:
            return {
                "label": label,
                "text": (description or "")[:220],
                "labelled": True,
            }

    return None


def extract_figures(pdf_path, output_dir, dpi=200, verbose=False):
    """Render every detected figure region and pair it with its caption.

    Returns {page_number: [figure records]}.
    """
    os.makedirs(output_dir, exist_ok=True)
    document = fitz.open(pdf_path)
    by_page = {}

    for page_number, page in enumerate(document, start=1):
        regions = detect_regions(page)
        if not regions:
            continue
        blocks = _text_blocks(page)

        records = []
        for index, region in enumerate(regions):
            caption = find_caption(region, blocks)
            filename = f"page_{page_number}_fig_{index}.png"
            path = os.path.join(output_dir, filename)
            try:
                pixmap = page.get_pixmap(clip=region, dpi=dpi)
                pixmap.save(path)
            except Exception:  # noqa: BLE001 - unrenderable region
                continue

            records.append({
                "file": filename,
                "page": page_number,
                "bbox": [round(v, 1) for v in region],
                "caption": (caption or {}).get("text", ""),
                "label": (caption or {}).get("label", ""),
                "labelled": bool(caption and caption["labelled"]),
            })

        if records:
            by_page[page_number] = records
            if verbose:
                labelled = sum(1 for r in records if r["labelled"])
                print(f"  page {page_number:4d}: {len(records)} figures, {labelled} captioned")

    document.close()
    return by_page


def caption_text(record):
    """The text used to make a figure findable."""
    parts = [record.get("label", ""), record.get("caption", "")]
    return " ".join(p for p in parts if p).strip()
