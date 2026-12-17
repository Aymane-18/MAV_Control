"""
extract_drop_patterns
    - chapter 22: read the per-drop ground patterns (contour maps) out of the
      USDA Forest Service drop-guide PDFs.

    For every map: the axes are calibrated from their tick labels; the contour
    lines are drawn from their exact vector paths onto a fine raster (8 px per
    point), the gaps where a level label interrupts a contour are closed by the
    label's own glyphs and by carrying open ends straight on; the regions
    between lines are then ranked by how many lines separate them from the
    outside. Contours are drawn at 0.5, 1, 2, 3, 4, 6, 8 and 10 gal per 100 sq
    ft, so depth n means coverage of at least the n-th level. The caption and
    the plot heading give the material and the drop conditions.

    usage: python tools/extract_drop_patterns.py <pdf> [<pdf> ...]
    writes water_release/drop_patterns.json
"""
import os, sys, re, json
from pathlib import Path
import numpy as np
import pdfplumber
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from collections import deque

LEVELS = [0.5, 1, 2, 3, 4, 6, 8, 10]
PX = 8          # raster pixels per PDF point
NUM = re.compile(r'^\d+(\.\d+)?$')


def title_floor(w, words):
    """top of the plot: the lowest 'Figure' caption or 'Length' axis title above this one"""
    above = [v['bottom'] for v in words if v['text'] in ('Length', 'Figure') and v['bottom'] < w['top'] - 5]
    return max(above) if above else 0.0


def plots_on_page(pg):
    """(x-axis tick words, y tick words, plot bbox in PDF points) for each map"""
    words = pg.extract_words(keep_blank_chars=False, use_text_flow=False)
    out = []
    for w in words:
        if w['text'] != 'Length':
            continue
        nxt = [v for v in words if abs(v['top'] - w['top']) < 2 and 0 < v['x0'] - w['x1'] < 8]
        if not nxt or not nxt[0]['text'].startswith('(feet'):
            continue
        # x tick labels: a row of numbers just above the axis title
        cand = [v for v in words if NUM.match(v['text']) and 0 < w['top'] - v['top'] < 40]
        if len(cand) < 3:
            continue
        row_top = max(v['top'] for v in cand)
        xt = sorted([v for v in cand if abs(v['top'] - row_top) < 2], key=lambda v: v['x0'])
        xs = np.array([(v['x0'] + v['x1']) / 2 for v in xt]); xv = np.array([float(v['text']) for v in xt])
        if len(xs) < 3 or np.ptp(xv) <= 0:
            continue
        ax, bx = np.polyfit(xv, xs, 1)
        # y tick labels: digits to the left of the x=0 position, above the tick
        # row. The labels are typeset with wide letter spacing, so join the
        # digit characters of each line instead of trusting word grouping.
        x0 = ax * 0 + bx
        ch = [c for c in pg.chars if (c['text'].isdigit() or c['text'] == '.') and x0 - 45 < c['x0'] and c['x1'] < x0 + 2
              and 0 < row_top - c['top'] < 260 and c['top'] > title_floor(w, words)]
        rows = {}
        for c in sorted(ch, key=lambda c: c['x0']):
            rows.setdefault(round(c['top']), []).append(c)
        yt = []
        for top, cs in rows.items():
            txt = ''.join(c['text'] for c in cs)
            if NUM.match(txt):
                yt.append(dict(text=txt, top=min(c['top'] for c in cs), bottom=max(c['bottom'] for c in cs)))
        # keep the tick ladder: from the bottom (the 0 label) upward, values
        # rising with even spacing; stops at stray digits such as caption text
        yt.sort(key=lambda v: -v['top'])
        ladder = []
        for v in yt:
            if not ladder:
                if float(v['text']) == 0.0:
                    ladder.append(v)
                continue
            if float(v['text']) <= float(ladder[-1]['text']):
                break
            if len(ladder) >= 2:
                d0 = ladder[0]['top'] - ladder[1]['top']; d = ladder[-1]['top'] - v['top']
                if abs(d - d0) > 0.2 * d0:
                    break
            ladder.append(v)
        yt = ladder
        if len(yt) < 2:
            continue
        ys = np.array([(v['top'] + v['bottom']) / 2 for v in yt]); yv = np.array([float(v['text']) for v in yt])
        if np.ptp(yv) <= 0 or 0.0 not in yv:
            continue
        ay, by = np.polyfit(yv, ys, 1)
        # contours may run above the top y tick (the frame is taller than the
        # tick ladder), so the search box reaches up to the plot heading
        top = max(title_floor(w, words) + 30, ay * yv.max() + by - 80)
        bbox = (ax * xv.min() + bx, top, ax * xv.max() + bx, ay * yv.min() + by - 1.0)
        out.append(dict(ax=ax, bx=bx, ay=ay, by=by, bbox=bbox, xmax=float(xv.max()), ymax=float(yv.max()),
                        title_top=w['top'], x_fit_res=float(np.abs(np.polyval([ax, bx], xv) - xs).max()),
                        y_fit_res=float(np.abs(np.polyval([ay, by], yv) - ys).max())))
    return out


def _adjacent(lab, barrier, axis, max_run):
    """pairs of regions facing each other across a barrier run no wider than max_run pixels"""
    L = lab if axis == 1 else lab.T
    B = barrier if axis == 1 else barrier.T
    pairs = set()
    for r in range(L.shape[0]):
        row, brow = L[r], B[r]
        idx = np.flatnonzero(np.diff(brow.astype(np.int8)))   # barrier run boundaries
        # a run starts at i+1 when brow goes 0->1, ends at j when 1->0
        starts = idx[brow[idx + 1]] + 1 if len(idx) else idx
        for s in starts:
            e = s
            while e < len(brow) and brow[e]:
                e += 1
            if s == 0 or e >= len(brow) or e - s > max_run:
                continue
            a, b = row[s - 1], row[e]
            if a and b and a != b:
                pairs.add((min(a, b), max(a, b)))
    return pairs


def is_tick(p, ybot):
    """a short vertical stroke standing on the x axis"""
    return np.ptp(p[:, 0]) < 3 and np.ptp(p[:, 1]) < 8 and p[:, 1].max() > ybot - 9


def raster_depth(pg, plot):
    """nesting depth of every point of the map, from a rendering of it.

    The contours are drawn from their exact vector paths; where a level label
    interrupts a contour, the label's own glyphs (thickened a little) close
    the gap. Regions of the plane between lines are then ranked by how many
    lines separate them from the outside."""
    x0, ytop, x1, ybot = plot['bbox']
    region = (x0 + 1.5, ytop, x1 - 1.5, ybot - 1.2)
    W = int((region[2] - region[0]) * PX); H = int((region[3] - region[1]) * PX)
    to_px = lambda p: [((x - region[0]) * PX, (y - region[1]) * PX) for x, y in p]
    img = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(img)
    for c in pg.curves + pg.lines:
        p = np.array(c['pts'], float)
        if p[:, 0].max() < region[0] or p[:, 0].min() > region[2] or p[:, 1].max() < region[1] or p[:, 1].min() > region[3]:
            continue
        if is_tick(p, ybot):
            continue
        dr.line(to_px(p), fill=255, width=3)
    lines = np.array(img) > 0
    # some maps draw a contour as many pieces with hairline gaps between them
    lines = ndi.binary_closing(lines, structure=np.ones((3, 3), bool), iterations=4)
    # the label glyphs, as printed: dark pixels of the page rendering that are
    # not contour lines, kept only near a contour (drops the plot heading)
    page = np.array(pg.crop(region).to_image(resolution=72 * PX).original.convert('L'))[:H, :W]
    dark = np.zeros_like(lines); dark[:page.shape[0], :page.shape[1]] = page < 140
    # blank out words with letters (headings, notes); labels are numbers only
    for w in pg.extract_words():
        if re.search(r'[A-Za-z]', w['text']):
            ya, yb = int((w['top'] - region[1]) * PX) - 4, int((w['bottom'] - region[1]) * PX) + 4
            xa, xb = int((w['x0'] - region[0]) * PX) - 4, int((w['x1'] - region[0]) * PX) + 4
            dark[max(ya, 0):max(yb, 0), max(xa, 0):max(xb, 0)] = False
    glyph = dark & ~ndi.binary_dilation(lines, iterations=3)
    near = ndi.binary_dilation(lines, iterations=int(8 * PX))
    gl, ng = ndi.label(glyph)
    keep = np.zeros(ng + 1, bool)
    if ng:
        keep[np.unique(gl[glyph & near])] = True
        sizes = ndi.sum(glyph, gl, np.arange(ng + 1))
        keep &= sizes < (12 * PX) ** 2
    keep[0] = False
    text = ndi.binary_dilation(keep[gl], iterations=int(1.0 * PX))
    # the rendering itself is the most faithful record of where ink is (some
    # vector pieces leave hairline gaps that the printed figure does not)
    ink = np.zeros_like(lines); ink[:page.shape[0], :page.shape[1]] = page < 200
    ink &= ndi.binary_dilation(lines, iterations=int(2 * PX))      # not the heading
    barrier = lines | text | ndi.binary_dilation(ink, iterations=1)
    # contour ends left open (a label gap, or a line stopped short): carry
    # each end straight on along its own direction until it meets another
    # line or label, at most 20 points. Contours may be drawn as many short
    # pieces, so an end is open only if no other piece starts or ends there.
    pieces = []
    for c in pg.curves + pg.lines:
        q = np.array(c['pts'], float)
        if len(q) < 2 or q[:, 0].max() < region[0] or q[:, 0].min() > region[2] or q[:, 1].max() < region[1] or q[:, 1].min() > region[3]:
            continue
        if (np.hypot(*(q[0] - q[-1])) < 0.6 and len(q) > 2) or is_tick(q, ybot):
            continue
        if np.ptp(q[:, 1]) < 0.5 and np.ptp(q[:, 0]) > 0.6 * (region[2] - region[0]):
            continue                                    # frame and axis lines
        pieces.append(q)
    key = lambda pt: (int(round(pt[0] * 1.5)), int(round(pt[1] * 1.5)))  # ~1 point snapping
    count = {}
    for q in pieces:
        for pt in (q[0], q[-1]):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    k = key(pt); k = (k[0] + dx, k[1] + dy)
                    count[k] = count.get(k, 0) + 1
    for q in pieces:
        for r in (q, q[::-1]):
            if count.get(key(r[-1]), 0) > 1:          # another piece continues here
                continue
            k = min(len(r) - 1, 4)
            v = r[-1] - r[-1 - k]; n_ = np.hypot(*v)
            if n_ < 1e-6:
                continue
            v = v / n_
            e = (r[-1] - np.array(region[:2])) * PX
            last = None
            for t in np.arange(1.5 * PX, 20 * PX, 0.5):
                xx, yy = int(e[0] + v[0] * t), int(e[1] + v[1] * t)
                if not (0 <= xx < W and 0 <= yy < H):
                    last = None
                    break
                if barrier[yy, xx]:
                    break
                last = (xx, yy)
            else:
                last = None
            if last is not None:
                ext = Image.new('L', (W, H), 0)
                ImageDraw.Draw(ext).line([tuple(e), last], fill=255, width=3)
                barrier = barrier | (np.array(ext) > 0)
    lab, n = ndi.label(~barrier)
    pairs = _adjacent(lab, barrier, 1, int(2.5 * PX)) | _adjacent(lab, barrier, 0, int(2.5 * PX))
    nb = {}
    for a, b in pairs:
        nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    # the bottom edge is the x axis: a pattern clipped by it is closed there
    outside = set(np.unique(np.concatenate((lab[0], lab[:, 0], lab[:, -1])))) - {0}
    depth = np.full(n + 1, -1, int)
    q = deque()
    for o in outside:
        depth[o] = 0; q.append(o)
    while q:
        a = q.popleft()
        for b in nb.get(a, ()):
            if depth[b] < 0:
                depth[b] = depth[a] + 1; q.append(b)
    depth[depth < 0] = 0
    dimg = depth[lab]
    # barrier pixels take the depth of the nearest region pixel
    idx = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    dimg = dimg[idx[0], idx[1]]
    # quality check: the area the contours span when their gaps are bridged
    # generously (lines closed over 6 points, holes filled) against the area
    # actually read as enclosed. A contour left open lets the inside leak out,
    # and the ratio drops.
    small = lines[::4, ::4]
    env = ndi.binary_fill_holes(ndi.binary_closing(small, iterations=int(6 * PX / 4)))
    enclosed = (dimg[::4, ::4] > 0) | small
    ratio = float(enclosed[env].mean()) if env.any() else 0.0
    return dimg, region, ratio


def coverage_grid(dimg, region, plot, dx=5.0, dy=1.0):
    H, W = dimg.shape
    xs = np.arange(0, plot['xmax'] + dx, dx)
    yb = (region[3] - plot['by']) / plot['ay']; yt = (region[1] - plot['by']) / plot['ay']
    ys = np.arange(0, max(yb, yt), dy)
    X, Y = np.meshgrid(xs, ys)
    px = ((plot['ax'] * X + plot['bx'] - region[0]) * PX).astype(int)
    py = ((plot['ay'] * Y + plot['by'] - region[1]) * PX).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    d = np.zeros(X.shape, int)
    d[ok] = dimg[py[ok], px[ok]]
    return xs, ys, d


def caption_for(pg, plot):
    """the 'Figure N' caption below the map"""
    text_words = pg.extract_words()
    below = [w for w in text_words if w['text'].startswith('Figure') and w['top'] > plot['title_top'] and w['top'] - plot['title_top'] < 120]
    if not below:
        return None
    top = min(w['top'] for w in below)
    lines = [w for w in text_words if top - 1 <= w['top'] <= top + 40]
    lines.sort(key=lambda w: (round(w['top']), w['x0']))
    return ' '.join(w['text'] for w in lines)


def parse_conditions(cap):
    c = {}
    f = lambda pat: (re.search(pat, cap, re.I) or [None, None])[1]
    for key, pat in (('airspeed_kn', r'air ?speed of (\d+(?:\.\d+)?) knots'), ('height_ft', r'drop height of (\d+(?:\.\d+)?) f'),
                     ('flow_gps', r'flow rate of (\d+(?:\.\d+)?) gal'), ('volume_gal', r'(?:carrying )?(\d[\d,]*)[- ]gallons? (?:of|with)'),
                     ('setting', r'coverage level setting of (\d+(?:\.\d+)?)')):
        v = f(pat)
        if v:
            c[key] = float(v.replace(',', ''))
    m = re.search(r'\b(water-enhancing gel|gum-thickened retardant|water|foam|gel|retardant)\b', cap, re.I)
    c['material'] = m.group(1).lower() if m else 'unspecified'
    c['computer_simulated'] = bool(re.search(r'computer[- ]simulated', cap, re.I))
    return c


def heading_for(pg, plot):
    """the plot heading (aircraft, tank, material, setting) above the map"""
    words = pg.extract_words(extra_attrs=['size'])
    x0, ytop, x1, ybot = plot['bbox']
    # headings are set in a large font; captions and contour labels are small
    ws = [w for w in words if x0 - 20 < w['x0'] < x1 + 20 and ytop - 30 < w['top'] < ybot - 10 and w['size'] >= 10.5]
    ws.sort(key=lambda w: (round(w['top']), w['x0']))
    return ' '.join(w['text'] for w in ws)


def main(pdfs):
    out, seen = [], set()
    for f in pdfs:
        with pdfplumber.open(f) as pdf:
            first = re.sub(r'\s+', ' ', (pdf.pages[0].extract_text() or ''))
            rep = (re.search(r'(\d{4}[–-]\d{4}[–-]MTDC)', first) or [None, os.path.basename(f)])[1]
            for i, pg in enumerate(pdf.pages):
                for plot in plots_on_page(pg):
                    key = (rep, i, round(plot['title_top']))
                    if key in seen:              # the same report downloaded twice
                        continue
                    seen.add(key)
                    cap = caption_for(pg, plot) or ''
                    head = heading_for(pg, plot)
                    dimg, region, qa = raster_depth(pg, plot)
                    xs, ys, depth = coverage_grid(dimg, region, plot, dx=5.0, dy=2.0)
                    depth = np.clip(depth, 0, len(LEVELS))
                    level = np.array([0.0] + LEVELS)[depth]
                    profile = level.max(axis=0)          # highest coverage across the track, along it
                    cond = parse_conditions(cap)
                    hc = parse_conditions(head)
                    for k, v in hc.items():
                        if cond.get(k) in (None, False, 'unspecified'):
                            cond[k] = v
                    out.append(dict(report=rep, file=os.path.basename(f), page=i + 1, heading=head[:200], caption=cap[:400],
                                    conditions=cond, x_step_ft=float(xs[1] - xs[0]), y_step_ft=float(ys[1] - ys[0]),
                                    x_max_ft=float(xs[-1]), y_max_ft=float(ys[-1]),
                                    profile=profile.tolist(),
                                    area_sqft={str(l): float((level >= l).sum() * (xs[1] - xs[0]) * (ys[1] - ys[0])) for l in LEVELS},
                                    calibration_residual_pt=max(plot['x_fit_res'], plot['y_fit_res']),
                                    max_depth=int(depth.max()), enclosed_fraction=qa,
                                    depth_rows=[''.join(str(v) for v in row) for row in depth]))
    here = Path(__file__).parents[1] / 'water_release'
    json.dump(out, open(here / 'drop_patterns.json', 'w'))
    for d in out:
        c = d['conditions']
        print(f"{d['report']:16s} p{d['page']:<3d} {str(c.get('material')):12s} V {c.get('volume_gal')} set {c.get('setting')} q {c.get('flow_gps')} "
              f"U {c.get('airspeed_kn')} h {c.get('height_ft')} sim {c['computer_simulated']} | depth {d['max_depth']} "
              f"cal {d['calibration_residual_pt']:.2f}pt enc {d['enclosed_fraction']:.2f} | {d['heading'][:60]}")
    print(len(out), 'maps')


if __name__ == '__main__':
    main(sys.argv[1:])
