"""Record the chapter 24 video: an ag aircraft flying several adjacent passes,
building up a sprayed field, drops drifting in the crosswind.
NOTE: drop-size spectrum is a placeholder (chapter 24 is not yet validated)."""
import sys, subprocess
sys.path.insert(0, '/home/user/MAV_Control/mavsim_python')
import numpy as np, warnings; warnings.filterwarnings('ignore')
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from stl import mesh as stl_mesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from water_release.spray_boom import spray, swath_metrics
from water_release.cloud_model import KNOT, FT, Wake
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
W, H, FPS = 1600, 900, 25
U_KN, HEIGHT_M, WIND_MS = 120.0, 4.0, 2.5
SPAN_M = 14.0
SWATH_M = 12.0                         # spacing between passes (< span, so they overlap)
N_PASS = 4
PASS_LEN = 300.0
EMPTY = 3000.0
U = U_KN * KNOT
M = 1 / FT                             # metres -> feet (the GL scene is drawn in feet)

print('simulating %d passes...' % N_PASS, flush=True)
passes = []
for i in range(N_PASS):
    y0 = (i - (N_PASS - 1) / 2) * SWATH_M
    r = spray(U=U, height_m=HEIGHT_M, span_m=SPAN_M, wind=(0.0, -WIND_MS), RH=0.5,
              pass_length_m=PASS_LEN, n_drops=45000, wake=Wake(SPAN_M, EMPTY, U),
              seed=10 + i, record=2, y_offset=y0)
    r['y0'] = y0
    passes.append(r)
    print('  pass %d y0=%+.0f m  on ground %.2f' % (i, y0, r['on_ground']), flush=True)

cmap = plt.get_cmap('YlGnBu')
LEV = [2, 5, 10, 20, 40]                                  # L/ha contours of the building field
LVCOL = [tuple(int(255 * v) for v in cmap(0.25 + 0.15 * i)[:3]) for i in range(len(LEV))]

# accumulate deposition on a field grid (feet)
DX = 8.0
all_x = np.concatenate([p['x'] / FT for p in passes])
all_y = np.concatenate([p['y'] / FT for p in passes])
x0g, x1g = all_x.min() - 20, all_x.max() + 20
y0g, y1g = all_y.min() - 20, all_y.max() + 20
nx, ny = int((x1g - x0g) / DX) + 1, int((y1g - y0g) / DX) + 1
field = np.zeros((ny, nx))                                # L/ha, filled as passes land

GAL = 3.785411784e-3
HECT = 1e4


def deposit(res, into):
    xi = ((res['x'] / FT - x0g) / DX).astype(int)
    yi = ((res['y'] / FT - y0g) / DX).astype(int)
    ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
    vol = res['w'][ok] / GAL * 3.785411784          # litres
    cell_ha = (DX * FT) ** 2 / HECT
    np.add.at(into, (yi[ok], xi[ok]), vol / cell_ha)


app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((164, 196, 150)); view.opts['fov'] = 55
# the field
ground = gl.GLMeshItem(vertexes=np.array([[[x0g - 200, y0g - 200, 0], [x1g + 200, y0g - 200, 0], [x1g + 200, y1g + 200, 0]],
                                          [[x0g - 200, y0g - 200, 0], [x1g + 200, y1g + 200, 0], [x0g - 200, y1g + 200, 0]]]),
                       color=(0.46, 0.55, 0.30, 1.0), smooth=False, glOptions='opaque')
view.addItem(ground)
grid = gl.GLGridItem(); grid.setSize(x1g - x0g + 400, y1g - y0g + 400); grid.setSpacing(100, 100)
grid.translate((x0g + x1g) / 2, (y0g + y1g) / 2, 0.3); grid.setColor((60, 80, 40, 80)); view.addItem(grid)
dep_img = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); dep_img.setGLOptions('translucent'); view.addItem(dep_img)


def refresh_field():
    rgba = np.zeros((ny, nx, 4), np.uint8)
    for i, lv in enumerate(LEV):
        rgba[field >= lv] = (*LVCOL[i], 235)
    dep_img.setData(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
    dep_img.resetTransform(); dep_img.scale(DX, DX, 1); dep_img.translate(x0g, y0g, 0.6)


pts = stl_mesh.Mesh.from_file('/home/user/MAV_Control/mavsim_python/viewers/aircraft1.stl').points.reshape(-1, 3)
body = 7.0 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.95, 0.80, 0.15)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque')
view.addItem(plane)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
drops_item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=2.2, color=(0.7, 0.85, 1, 0), pxMode=False)
drops_item.setGLOptions('translucent'); view.addItem(drops_item)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def hud(img, pass_i, cv_text):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 1020, 120), radius=10, fill=(8, 18, 10, 195))
    d.text((28, 20), 'CHAPTER 24 - AGRICULTURAL SPRAY: building a field, pass by pass', fill='white', font=F(20, True))
    d.text((28, 52), f'{U_KN:.0f} kn, boom {HEIGHT_M:.0f} m up, {SWATH_M:.0f} m swath spacing, {WIND_MS:.1f} m/s crosswind',
           fill=(210, 230, 212), font=F(14))
    d.text((28, 74), f'pass {pass_i} of {N_PASS}', fill=(255, 235, 150), font=F(14, True))
    d.text((28, 96), 'drop physics from chapter 23; drop-size spectrum is a PLACEHOLDER (chapter 24 not yet validated)',
           fill=(255, 150, 140), font=F(12, True))
    x0, y0 = W - 300, 12
    d.rounded_rectangle((x0, y0, W - 14, y0 + 176), radius=10, fill=(8, 18, 10, 195))
    d.text((x0 + 14, y0 + 8), 'deposition (litres/hectare)', fill='white', font=F(13, True))
    for i, lv in enumerate(LEV):
        yy = y0 + 34 + 27 * i
        d.rectangle((x0 + 16, yy, x0 + 44, yy + 18), fill=LVCOL[i])
        d.text((x0 + 54, yy), f'at least {lv}', fill=(226, 232, 230), font=F(13))
    if cv_text:
        d.rounded_rectangle((14, H - 60, 760, H - 14), radius=10, fill=(8, 18, 10, 200))
        d.text((28, H - 50), cv_text, fill=(190, 235, 195), font=F(16, True))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


cam = None
frame_no = 0
cv_text = ''
for pi, res in enumerate(passes):
    df = res['frames']
    y0 = res['y0']
    # fly the aircraft along the pass, drops appear and drift, then land into the field
    t_end = df[-1]['t']
    fi = 0
    t = 0.0
    x_plane = lambda tt: -0.5 * PASS_LEN * M + U * M * tt     # pass runs along x (feet)
    # the pass is simulated starting at x=0; shift the whole pass so it is centred
    shift = -0.5 * PASS_LEN * M
    while t < t_end + 1.2:
        while fi < len(df) - 1 and df[fi]['t'] < t:
            fi += 1
        fr = df[fi]; al = fr['alive']
        p = fr['pos'][al] * M; p = p + np.array([shift, 0, 0])
        rad = fr['r'][al]
        if len(p):
            c = np.clip((rad - 5e-5) / 3e-4, 0, 1)
            col = np.column_stack((0.55 + 0.4 * c, np.full(len(p), 0.78), np.ones(len(p)), np.full(len(p), 0.7)))
            drops_item.setData(pos=p, color=col, size=np.clip(rad * 6000, 1.0, 5.0))
        else:
            drops_item.setData(color=(0, 0, 0, 0))
        plane.setTransform(transform_from(Rb, np.array([x_plane(min(t, t_end)), y0 * M, HEIGHT_M * M])))
        # camera: high angled view of the whole field
        fc_x = (x0g + x1g) / 2
        tgt = np.array([fc_x, (y0g + y1g) / 2 - 40, 0.0, max((x1g - x0g), (y1g - y0g)) * 1.5, 52.0, 262.0])
        cam = tgt.copy() if cam is None else cam + 0.08 * (tgt - cam)
        view.opts['center'] = pg.Vector(*cam[:3]); view.opts['distance'] = cam[3]
        view.opts['elevation'] = cam[4]; view.opts['azimuth'] = cam[5]
        app.processEvents()
        ff.stdin.write(hud(grab(), pi + 1, cv_text).tobytes()); frame_no += 1
        t += 1.0 / FPS * 2.0                       # 2x physics speed
    deposit(res, field); refresh_field()
    # the combined field so far
    m = swath_metrics({'x': np.concatenate([passes[j]['x'] for j in range(pi + 1)]),
                       'y': np.concatenate([passes[j]['y'] for j in range(pi + 1)]),
                       'w': np.concatenate([passes[j]['w'] for j in range(pi + 1)]),
                       'applied_m3': sum(passes[j]['applied_m3'] for j in range(pi + 1))})
    cv_text = f'field so far: {pi + 1} swaths, across-field CV {m["cv"]:.2f} (lower = more even)'
    for _ in range(25):
        ff.stdin.write(hud(grab(), pi + 1, cv_text).tobytes()); frame_no += 1
# hold the finished field
last = hud(grab(), N_PASS, cv_text)
for _ in range(60):
    ff.stdin.write(last.tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)
