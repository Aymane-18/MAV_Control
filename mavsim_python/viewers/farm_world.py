"""
farm_world
    - chapters 28a onwards: scenery for replays of real spray flights, built
      with what the city world of chapters 15 to 17 taught (sky dome, sun
      shading baked into the colours, a ground picture with fields and
      roads, low-poly trees and buildings, a shadow under the aircraft), and
      schematic aircraft of the three Air Tractor types flown.

    Two things here are NOT data and must be labelled so wherever they are
    shown:
      - the scenery. The recorder logs are stored without their place, so
        the fields around the track, the roads, trees and farmsteads are
        invented. Only the treated crop (under the recorded spray runs) is
        placed from the data.
      - the aircraft shape. It is a schematic low-wing agricultural
        aeroplane sized to each type's span and length, not the maker's
        geometry.

    Rendering frame: x = east, y = north, z = up.
"""
import numpy as np
import pyqtgraph.opengl as gl
from scipy import ndimage

SUN = np.array([-0.45, -0.55, 0.70]); SUN = SUN / np.linalg.norm(SUN)
TYPES = {   # span, length (m) and trim colour
    'at802': dict(span=18.06, length=10.9, trim=(0.10, 0.25, 0.60)),
    'at502b': dict(span=15.85, length=10.0, trim=(0.70, 0.12, 0.10)),
    'at502b_2018': dict(span=15.85, length=10.0, trim=(0.10, 0.45, 0.30)),
    'at402b': dict(span=15.54, length=9.9, trim=(0.15, 0.15, 0.18)),
    'm18b': dict(span=17.70, length=9.47, trim=(0.85, 0.85, 0.88)),
    'thrush510g': dict(span=14.48, length=9.85, trim=(0.10, 0.35, 0.65)),
}


def _shade(color, normal, ambient=0.55):
    k = ambient + (1 - ambient) * max(0.0, float(np.dot(normal, SUN)))
    return (min(color[0] * k, 1), min(color[1] * k, 1), min(color[2] * k, 1), 1.0)


# ------------------------------------------------------------------ aircraft
def _loft(sections, color, n=14):
    """a body through elliptical sections [(x, half width, half height, z centre)], in body axes (x forward, y right, z down)"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = [np.column_stack((np.full(n, x), w * np.cos(a), zc + h * np.sin(a))) for x, w, h, zc in sections]
    tris = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris += [(r0[i], r1[i], r1[j]), (r0[i], r1[j], r0[j])]
    for r, s in ((rings[0], sections[0]), (rings[-1], sections[-1])):
        c = np.array([s[0], 0.0, s[3]])
        tris += [(c, r[i], r[(i + 1) % n]) for i in range(n)]
    return np.array(tris), np.tile(color, (len(tris), 1))


def _slab(corners_top, thickness, color):
    """a flat panel: four corners (x, y, z) of its upper face, in order; z down is positive"""
    t = np.array(corners_top, float); b = t + np.array([0, 0, thickness])
    q = [(t[0], t[1], t[2], t[3]), (b[3], b[2], b[1], b[0])] + [(t[i], b[i], b[(i + 1) % 4], t[(i + 1) % 4]) for i in range(4)]
    tris = []
    for p0, p1, p2, p3 in q:
        tris += [(p0, p1, p2), (p0, p2, p3)]
    return np.array(tris), np.tile(color, (len(tris), 1))


def ag_aircraft(kind, boom_fraction=0.75):
    """triangles (n, 3, 3) in body axes (x forward, y right, z down, metres) and a colour per triangle (before shading)"""
    T = TYPES[kind]; b, L = T['span'], T['length']
    yel, trim, glass, grey, dark = np.array((0.98, 0.80, 0.10)), np.array(T['trim']), np.array((0.16, 0.22, 0.30)), np.array((0.80, 0.82, 0.84)), np.array((0.10, 0.10, 0.11))
    xn = 0.42 * L                                              # nose
    parts = []
    parts.append(_loft([(xn, 0.02, 0.02, 0.0), (xn - 0.35, 0.22, 0.22, 0.0)], grey))                                   # spinner
    parts.append(_loft([(xn - 0.35, 0.42, 0.45, 0.0), (xn - 1.6, 0.52, 0.58, 0.02), (xn - 2.2, 0.60, 0.70, -0.05)], trim))   # cowl in the trim colour
    parts.append(_loft([(xn - 2.2, 0.60, 0.70, -0.05), (xn - 3.6, 0.66, 0.86, -0.16), (xn - 4.6, 0.62, 0.84, -0.18),         # hopper and cockpit
                        (xn - 6.2, 0.46, 0.62, -0.10), (xn - L + 1.2, 0.22, 0.36, -0.12), (xn - L + 0.1, 0.06, 0.14, -0.18)], yel))
    parts.append(_loft([(xn - 3.9, 0.10, 0.06, -0.92), (xn - 4.3, 0.38, 0.34, -0.98), (xn - 5.1, 0.36, 0.34, -0.95), (xn - 5.9, 0.10, 0.08, -0.70)], glass, n=10))  # canopy
    # wing: constant chord, low, a little dihedral
    c, xw, zr, dih = 0.105 * b, xn - 3.0, 0.42, np.tan(np.radians(4.0))
    for s in (-1, 1):
        ytip = s * b / 2; ztip = zr - dih * b / 2
        parts.append(_slab([(xw, 0, zr), (xw, ytip, ztip), (xw - 0.92 * c, ytip, ztip), (xw - c, 0, zr)][::s], 0.20, yel))
        parts.append(_slab([(xw, ytip - s * 0.45, ztip - 0.02), (xw, ytip, ztip - 0.02), (xw - 0.92 * c, ytip, ztip - 0.02), (xw - 0.92 * c, ytip - s * 0.45, ztip - 0.02)][::s], 0.03, trim))  # tip band
        # boom under the trailing edge, with drop pipes
        yb = s * boom_fraction * b / 2; zb = zr + 0.32 - dih * abs(yb) * 0.9
        parts.append(_slab([(xw - c - 0.10, 0, zr + 0.32), (xw - c - 0.10, yb, zb), (xw - c - 0.20, yb, zb), (xw - c - 0.20, 0, zr + 0.32)][::s], 0.06, grey))
        # main gear
        parts.append(_slab([(xw - 0.2, s * 1.25, zr + 0.1), (xw - 0.2, s * 1.40, zr + 0.1), (xw - 0.45, s * 1.40, zr + 0.1), (xw - 0.45, s * 1.25, zr + 0.1)][::s], 0.95, grey))
        parts.append(_loft([(xw + 0.05, 0.11, 0.36, zr + 1.05), (xw - 0.70, 0.11, 0.36, zr + 1.05)], dark, n=10)[0:2])
        parts[-1] = (parts[-1][0] + np.array([0, s * 1.33, 0]), parts[-1][1])
        # tailplane
        xt = xn - L + 1.5; yt = s * 0.19 * b
        parts.append(_slab([(xt, 0, -0.20), (xt - 0.15, yt, -0.20), (xt - 1.05, yt, -0.20), (xt - 1.25, 0, -0.20)][::s], 0.10, yel))
    # fin and rudder
    xt = xn - L + 1.6
    fin = np.array([(xt, 0.0, -0.25), (xt - 0.75, 0.0, -1.85), (xt - 1.55, 0.0, -1.85), (xt - 1.50, 0.0, -0.20)])
    for s in (-1, 1):
        p = fin + np.array([0, s * 0.05, 0]); order = [0, 1, 2, 3][::s]
        parts.append((np.array([(p[order[0]], p[order[1]], p[order[2]]), (p[order[0]], p[order[2]], p[order[3]])]), np.tile(trim if True else yel, (2, 1))))
    parts.append(_loft([(xn - L + 0.5, 0.05, 0.14, 0.30), (xn - L + 0.25, 0.05, 0.14, 0.30)], dark, n=8))            # tailwheel
    tris = np.concatenate([p[0] for p in parts]); cols = np.concatenate([p[1] for p in parts])
    return tris, cols


def aircraft_item(kind, scale=1.0):
    """(GLMeshItem, triangles in body axes) with the sun baked in for level flight"""
    tris, cols = ag_aircraft(kind)
    tris = tris * scale
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    light = np.array([0.35, 0.2, -0.9]); light /= np.linalg.norm(light)                 # from above (-z body) and ahead
    k = 0.55 + 0.45 * np.abs(nrm @ light)
    fc = np.column_stack((np.clip(cols * k[:, None] * 1.05, 0, 1), np.ones(len(tris))))
    verts = tris.reshape(-1, 3); faces = np.arange(len(verts)).reshape(-1, 3)
    return gl.GLMeshItem(meshdata=gl.MeshData(vertexes=verts, faces=faces, faceColors=fc), smooth=False, shader=None, glOptions='opaque'), tris


def save_stl(kind, path):
    """the schematic aircraft as an STL file (body axes), for use elsewhere"""
    from stl import mesh as stl_mesh
    tris, _ = ag_aircraft(kind)
    m = stl_mesh.Mesh(np.zeros(len(tris), dtype=stl_mesh.Mesh.dtype)); m.vectors[:] = tris; m.save(path)


# ------------------------------------------------------------------- scenery
def add_sky(view, centre):
    md = gl.MeshData.sphere(rows=24, cols=48, radius=30000.)
    v = md.vertexes(); z = np.clip(v[:, 2] / 30000., 0, 1)
    horizon = np.array([0.86, 0.91, 0.96, 1]); zenith = np.array([0.30, 0.55, 0.88, 1])
    colors = horizon + (zenith - horizon) * (z[:, None] ** 0.6)
    colors[v[:, 2] < 0] = (0.52, 0.60, 0.42, 1)
    md.setVertexColors(colors)
    sky = gl.GLMeshItem(meshdata=md, smooth=True, shader=None, glOptions='opaque'); sky.translate(centre[0], centre[1], -60)
    view.addItem(sky)


def treated_mask(x, y, on, width, x0, y0, n, res):
    """cells of the ground picture that lie under recorded spray, closed up into whole fields"""
    m = np.zeros((n[0], n[1]), bool)
    k = np.where(on)[0]
    for dx in np.linspace(-width / 2, width / 2, 5):
        for dy in np.linspace(-width / 2, width / 2, 5):
            i = ((x[k] + dx - x0) / res).astype(int); j = ((y[k] + dy - y0) / res).astype(int)
            ok = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1]); m[i[ok], j[ok]] = True
    r = int(60 / res)
    closed = ndimage.binary_closing(np.pad(m, r), structure=np.ones((2 * r + 1, 2 * r + 1)))[r:-r, r:-r]
    return ndimage.gaussian_filter(closed.astype(float), 14.0 / res) > 0.5          # rounded corners, no staircase


def add_ground(view, T, margin=1500.0, res=None, seed=7):
    """the ground picture: the treated crop where the data put it, invented farmland around it.
    Returns dict(x0, y0, res, treated, trees, barns) for the rest of the scenery."""
    on = T['on'] == 1
    if res is None:                                            # 2 m where the picture stays under about 40 million cells
        res = 2.0 if (np.ptp(T['x'][on]) + 2 * margin) * (np.ptp(T['y'][on]) + 2 * margin) / 4.0 < 4e7 else 3.0
    x0, x1 = T['x'][on].min() - margin, T['x'][on].max() + margin; y0, y1 = T['y'][on].min() - margin, T['y'][on].max() + margin
    n = (int((x1 - x0) / res), int((y1 - y0) / res)); rng = np.random.default_rng(seed)
    E, N = np.meshgrid(x0 + (np.arange(n[0]) + 0.5) * res, y0 + (np.arange(n[1]) + 0.5) * res, indexing='ij')
    # the direction the passes run, for the crop rows
    d = np.radians(T['dirn'][on]); ang = 0.5 * np.arctan2(np.mean(np.sin(2 * d)), np.mean(np.cos(2 * d)))   # bearing, modulo 180 deg
    u = np.array([np.sin(ang), np.cos(ang)]); across = E * u[1] - N * u[0]; along = E * u[0] + N * u[1]
    # invented patchwork, laid out along the same direction as the passes
    field_colors = np.array([(0.47, 0.60, 0.30), (0.60, 0.66, 0.33), (0.74, 0.68, 0.42), (0.40, 0.53, 0.28), (0.56, 0.48, 0.33), (0.68, 0.72, 0.40), (0.34, 0.47, 0.25)])
    ia, ib = np.floor((across + 137) / 420).astype(int), np.floor((along + 61) / 610).astype(int)
    fi = (ia * 7 + ib * 13) % len(field_colors)
    img = field_colors[fi] * (1 + 0.035 * np.sin(across / (2.5 + (fi % 3)))[..., None])
    da, db = np.abs(across + 137 - np.round((across + 137) / 420) * 420), np.abs(along + 61 - np.round((along + 61) / 610) * 610)
    img[(da < 3) | (db < 3)] = (0.36, 0.42, 0.26)                                        # field margins
    road = ((np.round((across + 137) / 420) % 4 == 0) & (da < 5)) | ((np.round((along + 61) / 610) % 3 == 0) & (db < 5))
    img[road] = (0.62, 0.58, 0.50)                                                       # gravel farm roads
    treated = treated_mask(T['x'], T['y'], on, T['width'], x0, y0, n, res)
    edge = treated & ~ndimage.binary_erosion(treated, iterations=2)
    crop = np.array((0.24, 0.47, 0.20)); rows = 0.5 + 0.5 * np.sin(2 * np.pi * across / 9.0)
    img[treated] = (crop[None, :] * (0.86 + 0.20 * rows[treated])[:, None])
    img[edge] = (0.30, 0.36, 0.22)
    coarse = ndimage.zoom(rng.standard_normal((n[0] // 12 + 2, n[1] // 12 + 2)), 12, order=1)[:n[0], :n[1]]     # soft mottling, not pixel noise
    img *= (1 + 0.035 * coarse + 0.008 * rng.standard_normal(n))[..., None]
    rgba = np.concatenate((np.clip(img, 0, 1) * 255, np.full(n + (1,), 255)), axis=2).astype(np.ubyte)
    item = gl.GLImageItem(rgba, smooth=True); item.scale(res, res, 1); item.translate(x0, y0, 0.0); item.setGLOptions('opaque'); view.addItem(item)
    ext = 30000.0                                            # the far ground sits well below the picture, so the two never flicker
    view.addItem(gl.GLMeshItem(vertexes=np.array([[[-ext, -ext, -12.0], [ext, -ext, -12.0], [ext, ext, -12.0]], [[-ext, -ext, -12.0], [ext, ext, -12.0], [-ext, ext, -12.0]]]) + np.array([x0, y0, 0]),
                               color=(0.50, 0.58, 0.36, 1.0), smooth=False, glOptions='opaque'))
    # windbreaks along some field margins and a few farmsteads, kept off the treated crop and its approaches
    clear = ~ndimage.binary_dilation(treated, iterations=int(140 / res))
    trees, barns = [], []
    for a_line in np.unique(np.round((across + 137) / 420))[::2]:
        for s_ in np.arange(along.min(), along.max(), 14.0):
            if (np.floor(s_ / 610) + a_line) % 3 != 0: continue
            p = (a_line * 420 - 137 + 7) * np.array([u[1], -u[0]]) + s_ * u
            i, j = int((p[0] - x0) / res), int((p[1] - y0) / res)
            if 0 <= i < n[0] and 0 <= j < n[1] and clear[i, j] and not road[i, j]:
                trees.append((p[0] + rng.normal(0, 1.5), p[1] + rng.normal(0, 1.5), rng.uniform(9, 16)))
    for _ in range(60):
        i, j = rng.integers(20, n[0] - 20), rng.integers(20, n[1] - 20)
        if clear[i, j] and road[max(i - 8, 0):i + 8, max(j - 8, 0):j + 8].any() and len(barns) < 9:
            barns.append((x0 + i * res, y0 + j * res, rng.uniform(0, np.pi)))
    add_trees(view, trees + [(bx + rng.normal(0, 30), by + rng.normal(0, 30), rng.uniform(8, 14)) for bx, by, _ in barns for _k in range(6)])
    add_farmsteads(view, barns, rng)
    return dict(x0=x0, y0=y0, res=res, treated=treated, heading=ang)


def add_trees(view, trees):
    if not trees: return
    verts, faces, colors = [], [], []
    rng = np.random.default_rng(5); k = 6; ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    for (e, n, h) in trees:
        r = 0.34 * h; g = np.array((0.18, 0.38, 0.16)) * rng.uniform(0.8, 1.2); base = len(verts)
        verts.append((e, n, h)); verts.append((e, n, h * 0.22))
        verts += [(e + r * np.cos(a), n + r * np.sin(a), h * 0.55) for a in ang]
        for i in range(k):
            j = (i + 1) % k; nrm = np.array((np.cos(ang[i] + np.pi / k), np.sin(ang[i] + np.pi / k), 0.7))
            faces.append((base, base + 2 + i, base + 2 + j)); colors.append(_shade(g, nrm / np.linalg.norm(nrm), 0.5))
            nrm[2] = -0.5
            faces.append((base + 1, base + 2 + j, base + 2 + i)); colors.append(_shade(g * 0.8, nrm / np.linalg.norm(nrm), 0.5))
    md = gl.MeshData(vertexes=np.array(verts, float), faces=np.array(faces), faceColors=np.array(colors))
    view.addItem(gl.GLMeshItem(meshdata=md, smooth=False, shader=None, drawEdges=False, glOptions='opaque'))


def add_farmsteads(view, barns, rng):
    if not barns: return
    verts, faces, colors = [], [], []
    for bx, by, rot in barns:
        for k_, (dx, dy, hl, hw, h, wall, roof) in enumerate(((0, 0, 14, 7, 6, (0.62, 0.22, 0.18), (0.45, 0.46, 0.48)), (26, 8, 7, 5, 4, (0.88, 0.86, 0.80), (0.40, 0.28, 0.24)),
                                                             (-18, 16, 4, 4, 11, (0.80, 0.82, 0.84), (0.70, 0.72, 0.74)))):
            c, s = np.cos(rot), np.sin(rot); cx, cy = bx + c * dx - s * dy, by + s * dx + c * dy
            base = len(verts)
            loc = [(-hl, -hw, 0), (hl, -hw, 0), (hl, hw, 0), (-hl, hw, 0), (-hl, -hw, h), (hl, -hw, h), (hl, hw, h), (-hl, hw, h), (-hl, 0, h + 0.6 * hw), (hl, 0, h + 0.6 * hw)]
            verts += [(cx + c * px - s * py, cy + s * px + c * py, pz) for px, py, pz in loc]
            R2 = lambda nx, ny, nz: np.array((c * nx - s * ny, s * nx + c * ny, nz))
            for (a, b_, c_, d), nrm in (((0, 1, 5, 4), (0, -1, 0)), ((1, 2, 6, 5), (1, 0, 0)), ((2, 3, 7, 6), (0, 1, 0)), ((3, 0, 4, 7), (-1, 0, 0))):
                faces += [(base + a, base + b_, base + c_), (base + a, base + c_, base + d)]; colors += [_shade(wall, R2(*nrm))] * 2
            for (a, b_, c_, d), nrm in (((4, 5, 9, 8), (0, -0.6, 0.8)), ((6, 7, 8, 9), (0, 0.6, 0.8))):
                faces += [(base + a, base + b_, base + c_), (base + a, base + c_, base + d)]; colors += [_shade(roof, R2(*nrm), 0.6)] * 2
            faces += [(base + 4, base + 8, base + 7), (base + 5, base + 6, base + 9)]; colors += [_shade(wall, R2(-1, 0, 0)), _shade(wall, R2(1, 0, 0))]
    md = gl.MeshData(vertexes=np.array(verts, float), faces=np.array(faces), faceColors=np.array(colors))
    view.addItem(gl.GLMeshItem(meshdata=md, smooth=False, shader=None, drawEdges=False, glOptions='opaque'))


# ---------------------------------------------------------------- colour scale
def ratio_colour(ratio):
    """delivered / asked for -> colour, as in chapters 26 and 27: red too little, green as asked, blue too much"""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('RdYlGn'); r = np.clip(np.asarray(ratio, float), 0, 2)
    c = np.zeros(r.shape + (3,)); lo = r <= 1
    c[lo] = np.array(cmap(0.08 + 0.80 * r[lo]))[:, :3]
    t = (r[~lo] - 1)[:, None]
    c[~lo] = (1 - t) * np.array(cmap(0.88))[:3] + t * np.array([0.10, 0.25, 0.75])
    return c
