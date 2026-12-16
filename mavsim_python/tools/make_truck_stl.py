"""
make_truck_stl
    - builds viewers/truck.stl: a semi-truck with an open-top cargo bed
    - local frame: x forward, y left, z up, origin on the ground at the
      middle of the truck; sizes in meters
    - each triangle's STL "attribute" field holds a part number so the
      viewer can color the parts (see PART_COLORS)

    Run from mavsim_python:  python tools/make_truck_stl.py
"""
import os
import numpy as np
from stl import mesh

LENGTH = 16.0
WIDTH = 2.5
BED = dict(x0=-7.8, x1=3.6, floor=1.35, wall_top=2.75, wall=0.08)   # open cargo bed
PART_COLORS = {                      # part number -> RGB
    1: (0.80, 0.10, 0.08),           # cab body
    2: (0.12, 0.18, 0.26),           # glass
    3: (0.93, 0.62, 0.18),           # cargo bed walls
    4: (0.55, 0.40, 0.25),           # bed floor (wood)
    5: (0.16, 0.16, 0.17),           # chassis, fenders
    6: (0.07, 0.07, 0.07),           # tires
    7: (0.75, 0.76, 0.78),           # hubs, bumper, grille
    8: (1.00, 0.95, 0.70),           # head lights
    9: (0.85, 0.10, 0.05),           # tail lights
}


def box(x0, x1, y0, y1, z0, z1, part, tris, top=True, bottom=False):
    v = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float)
    quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    if top:
        quads.append((4, 5, 6, 7))
    if bottom:
        quads.append((3, 2, 1, 0))
    for a, b, c, d in quads:
        tris.append((v[a], v[b], v[c], part))
        tris.append((v[a], v[c], v[d], part))


def quad(p0, p1, p2, p3, part, tris):
    tris.append((np.array(p0, float), np.array(p1, float), np.array(p2, float), part))
    tris.append((np.array(p0, float), np.array(p2, float), np.array(p3, float), part))


def wheel(xc, yc, r, w, tris, n=18):
    # tire: cylinder along y; hub disk on the outer side
    ang = np.linspace(0, 2 * np.pi, n + 1)
    y_out = yc + np.sign(yc) * w / 2
    y_in = yc - np.sign(yc) * w / 2
    for k in range(n):
        a0, a1 = ang[k], ang[k + 1]
        p = lambda a, y, rr=r: (xc + rr * np.cos(a), y, r + rr * np.sin(a))
        quad(p(a0, y_in), p(a1, y_in), p(a1, y_out), p(a0, y_out), 6, tris)
        tris.append((np.array((xc, y_out, r)), np.array(p(a0, y_out)), np.array(p(a1, y_out)), 6))
        tris.append((np.array((xc, y_out + 0.01 * np.sign(yc), r)), np.array(p(a0, y_out + 0.01 * np.sign(yc), 0.55 * r)),
                     np.array(p(a1, y_out + 0.01 * np.sign(yc), 0.55 * r)), 7))
        tris.append((np.array((xc, y_in, r)), np.array(p(a1, y_in)), np.array(p(a0, y_in)), 6))


def build():
    tris = []
    hw = WIDTH / 2
    # chassis rails and fenders
    box(-8.0, 7.6, -0.55, 0.55, 0.55, 1.15, 5, tris, bottom=True)
    # ---- cab (front), with a sloped windshield
    cx0, cx1 = 4.0, 7.6
    box(cx0, cx1, -hw, hw, 1.0, 2.3, 1, tris, top=False)                       # lower cab
    # upper cab: back wall, roof, sides, sloped windshield
    zt, zb = 3.5, 2.3
    xs = cx1 - 0.55                                                           # top of windshield
    quad((cx0, -hw, zb), (cx0, hw, zb), (cx0, hw, zt), (cx0, -hw, zt), 1, tris)   # back
    quad((cx0, -hw, zt), (cx0, hw, zt), (xs, hw, zt), (xs, -hw, zt), 1, tris)     # roof
    quad((cx1, -hw, zb), (cx1, hw, zb), (xs, hw, zt), (xs, -hw, zt), 2, tris)     # windshield
    for y in (-hw, hw):
        quad((cx0, y, zb), (cx1, y, zb), (xs, y, zt), (cx0, y, zt), 1, tris)      # side
        quad((cx0 + 0.9, y * 1.002, 2.45), (cx1 - 0.35, y * 1.002, 2.45),
             (xs - 0.1, y * 1.002, 3.3), (cx0 + 0.9, y * 1.002, 3.3), 2, tris)     # side window
    # roof fairing above the cab
    box(cx0, cx0 + 1.6, -hw + 0.15, hw - 0.15, zt, zt + 0.45, 1, tris)
    # bumper, grille, lights
    box(cx1, cx1 + 0.25, -hw, hw, 0.6, 1.0, 7, tris)
    box(cx1 + 0.001, cx1 + 0.03, -0.7, 0.7, 1.1, 2.1, 7, tris)
    for y in (-hw + 0.35, hw - 0.35):
        box(cx1 + 0.001, cx1 + 0.05, y - 0.25, y + 0.25, 1.25, 1.5, 8, tris)
    # exhaust stacks
    for y in (-hw - 0.08, hw + 0.08):
        box(cx0 - 0.2, cx0 - 0.05, y - 0.07, y + 0.07, 1.2, 4.2, 7, tris)
    # ---- open cargo bed
    b = BED
    box(b['x0'], b['x1'], -hw, hw, 1.15, b['floor'], 4, tris)                  # floor
    t = b['wall']
    box(b['x0'], b['x1'], -hw, -hw + t, b['floor'], b['wall_top'], 3, tris)      # side walls
    box(b['x0'], b['x1'], hw - t, hw, b['floor'], b['wall_top'], 3, tris)
    box(b['x0'], b['x0'] + t, -hw, hw, b['floor'], b['wall_top'], 3, tris)       # tail gate
    box(b['x1'] - t, b['x1'], -hw, hw, b['floor'], b['wall_top'] + 0.4, 3, tris)  # front wall (taller)
    for x in np.linspace(b['x0'] + 1.2, b['x1'] - 1.2, 5):                     # wall ribs
        for y in (-hw - 0.03, hw + 0.03):
            box(x - 0.06, x + 0.06, y - 0.03, y + 0.03, b['floor'], b['wall_top'], 7, tris)
    for y in (-hw + 0.3, hw - 0.3):                                            # tail lights
        box(b['x0'] - 0.03, b['x0'], y - 0.2, y + 0.2, 1.2, 1.4, 9, tris)
    # ---- wheels: steer axle, two drive axles, two trailer axles (duals)
    r, w = 0.52, 0.32
    for xa in (6.3, 2.4, 1.2, -5.0, -6.2):
        for y in (-hw + 0.2, hw - 0.2):
            wheel(xa, y, r, w, tris)
    return tris


def main():
    tris = build()
    m = mesh.Mesh(np.zeros(len(tris), dtype=mesh.Mesh.dtype))
    for k, (a, b, c, part) in enumerate(tris):
        m.vectors[k] = np.array([a, b, c])
        m.attr[k] = part
    m.update_normals()
    out = os.path.join(os.path.dirname(__file__), '..', 'viewers', 'truck.stl')
    m.save(os.path.abspath(out))
    print(f'wrote {os.path.abspath(out)}: {len(tris)} triangles')


if __name__ == '__main__':
    main()
