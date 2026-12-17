"""Intro animada 'Welcome to Vlogmas | Lina Ramos' v2 (9:16, 15 s).

Lina se anima como marioneta 2D por capas (piernas, brazos con codo, torso y
cabeza): camina con saltitos, parpadea, mueve el pelo, lanza un beso con la
mano, entra desde un costado, lleva las manos a las mejillas y guiña un ojo.
La portada escribe su título. Música original sintetizada con aire colombiano
(tiple rasgueado, maracas, guacharaca, tambora y campanitas).

Uso: python3 rig.py && python3 animate.py [carpeta_salida]
     ONLY=0,30,60 python3 animate.py  -> sólo esos fotogramas (pruebas)
"""
import math
import os
import subprocess
import sys
import wave

import cv2
import numpy as np
from scipy.signal import lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
FRAMES = os.path.join(OUT, "_frames_v2")
os.makedirs(FRAMES, exist_ok=True)

W, H, FPS, DUR = 1080, 1920, 30, 15.0
N = int(DUR * FPS)
SR = 44100
rng = np.random.default_rng(11)
S0 = W / 1024.0
Y0 = (H - 1536 * S0) / 2

# ------------------------------------------------------------------ util
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def sm(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)

def ease_out_back(x, s=1.6):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2

def lerp(a, b, k):
    return a + (b - a) * k

def win(t, a, b, f):
    return sm((t - a) / f) * sm((b - t) / f)

def M_rot(theta, cx, cy):
    """rotación (rad, positivo = horario en pantalla) alrededor de (cx,cy), 3x3"""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1]], np.float64)

def M_tr(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)

def M_sc(sx, sy, cx, cy):
    return np.array([[sx, 0, cx - sx * cx], [0, sy, cy - sy * cy], [0, 0, 1]], np.float64)

PLATE = M_sc(S0, S0, 0, 0) @ np.eye(3)
PLATE[1, 2] = Y0

def apply(M, x, y):
    v = M @ np.array([x, y, 1.0])
    return v[0], v[1]

# ------------------------------------------------------------------ assets
def load_rgba(name):
    a = cv2.imread(os.path.join(PARTS, name + ".png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    a[..., :3] *= a[..., 3:]          # premultiplicado
    return a

def make_plate(img):
    ih, iw = img.shape[:2]
    sharp = cv2.resize(img, (W, int(round(ih * S0))), interpolation=cv2.INTER_LANCZOS4)
    sb = H / ih
    bg = cv2.resize(img, (int(round(iw * sb)), H), interpolation=cv2.INTER_AREA)
    x0 = (bg.shape[1] - W) // 2
    bg = cv2.GaussianBlur(bg[:, x0:x0 + W], (0, 0), 28) * 0.92 + 0.06
    plate = bg.copy()
    y0 = (H - sharp.shape[0]) // 2
    hh = sharp.shape[0]
    a = np.ones((hh, 1, 1), np.float32)
    f = 40
    r = np.linspace(0, 1, f, dtype=np.float32)[:, None, None]
    a[:f] = r
    a[-f:] = r[::-1]
    plate[y0:y0 + hh] = sharp * a + plate[y0:y0 + hh] * (1 - a)
    return plate

rd = lambda p: cv2.imread(p).astype(np.float32) / 255
BG = make_plate(rd(os.path.join(HERE, "bg_clean.png")))
COVER = make_plate(rd(os.path.join(HERE, "..", "portada.png")))
COVER_BLANK = make_plate(rd(os.path.join(PARTS, "cover_blank.png")))
tm = cv2.imread(os.path.join(PARTS, "cover_textmask.png"), 0).astype(np.float32) / 255
tm = cv2.GaussianBlur(tm, (0, 0), 1.5)
TXT = np.zeros((H, W), np.float32)
TXT[int(Y0):int(Y0) + int(round(1536 * S0))] = cv2.resize(tm, (W, int(round(1536 * S0))))

LEG_L, LEG_R = load_rgba("leg_l"), load_rgba("leg_r")
ARM_L_UP, ARM_L_FO = load_rgba("arm_l_up"), load_rgba("arm_l_fore")
ARM_R_UP, ARM_R_FO = load_rgba("arm_r_up"), load_rgba("arm_r_fore")
TORSO = load_rgba("torso")

# esqueleto (coordenadas de la ilustración original 1024x1536)
HIP_L, HIP_R = (455, 925), (585, 925)
SH_L, EL_L, TIP_L = (384, 650), (350, 772), (285, 992)
SH_R, EL_R, TIP_R = (655, 640), (692, 772), (760, 992)
NECK = (528, 515)
HEAD_C = (515, 400)
LIPS = (520, 457)
FEET = (445, 1485)
EYE_L = dict(c=(478, 411), a=12, b=7, ang=-12, skin=(482, 430), out=-1)
EYE_R = dict(c=(531, 396), a=17, b=7, ang=-14, skin=(540, 416), out=1)

def seg(p, q):
    return math.hypot(q[0] - p[0], q[1] - p[1]), math.atan2(q[1] - p[1], q[0] - p[0])

UL_L, UA_L = seg(SH_L, EL_L)
FL_L, FA_L = seg(EL_L, TIP_L)
UL_R, UA_R = seg(SH_R, EL_R)
FL_R, FA_R = seg(EL_R, TIP_R)

def ik(sh, target, l1, l2, outward):
    """ángulos absolutos (brazo, antebrazo) para llevar la punta de la mano a target"""
    dx, dy = target[0] - sh[0], target[1] - sh[1]
    d = min(math.hypot(dx, dy), l1 + l2 - 1e-3)
    base = math.atan2(dy, dx)
    cosa = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)
    a = math.acos(cosa) * outward
    ua = base + a
    el = (sh[0] + l1 * math.cos(ua), sh[1] + l1 * math.sin(ua))
    fa = math.atan2(target[1] - el[1], target[0] - el[0])
    return ua, fa

def angle_lerp(a, b, k):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * k

# poses objetivo
KISS_R = ik(SH_R, (538, 462), UL_R, FL_R, -1)       # mano a los labios (codo hacia afuera)
BLOW_R = (KISS_R[0] - 0.25, KISS_R[1] + 0.95)       # la mano se abre hacia la cámara
HEART_L = ik(SH_L, (432, 505), UL_L, FL_L, 1)
HEART_R = ik(SH_R, (612, 492), UL_R, FL_R, -1)

# ------------------------------------------------------------------ cara: parpadeo y pelo
def eye_close(img, e, amt):
    """pinta el párpado bajando sobre el ojo y, al cerrarse, una línea de pestañas curva"""
    if amt <= 0.02:
        return
    cx, cy = e["c"]
    a, b = e["a"], e["b"]
    x0, y0 = int(cx - a - 8), int(cy - b - 10)
    roi = img[y0:y0 + 2 * b + 22, x0:x0 + 2 * a + 16]
    sx_, sy_ = e["skin"]
    patch = img[sy_ - 3:sy_ + 3, sx_ - 3:sx_ + 3]
    skin = patch[..., :3].reshape(-1, 3).mean(0) / max(1e-3, patch[..., 3].mean())
    hh, ww = roi.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    th = math.radians(e["ang"])
    lx = (xx + x0 - cx) * math.cos(th) + (yy + y0 - cy) * math.sin(th)
    ly = -(xx + x0 - cx) * math.sin(th) + (yy + y0 - cy) * math.cos(th)
    beff = np.where(ly < 0, b + 4.5, b + 1.0)
    inside = (lx / (a + 2)) ** 2 + (ly / beff) ** 2
    ell = np.clip((1.0 - inside) / 0.3, 0, 1)
    edge = -b - 4.5 + (2 * b + 5.5) * amt
    cover = ell * np.clip((edge - ly) / 1.5, 0, 1)
    # párpado: piel con un leve sombreado rosado arriba (maquillaje) y más claro abajo
    g = np.clip((ly + b + 4) / (2 * b + 4), 0, 1)[..., None]
    lidc = skin * (0.86 + 0.13 * g) * np.array([0.97, 0.98, 1.01], np.float32)
    lidc = np.clip(lidc, 0, 1) * roi[..., 3:4]
    roi[..., :3] = roi[..., :3] * (1 - cover[..., None]) + lidc * cover[..., None]
    if amt > 0.6:
        k = sm((amt - 0.6) / 0.3)
        # línea de pestañas: arco hacia abajo (ojo feliz) con delineado hacia la esquina externa
        curve = edge - 1.5 + 3.0 * (1 - (lx / a) ** 2)
        wing = np.clip((np.abs(lx) - a * 0.75) / (a * 0.4), 0, 1) * (lx * e["out"] > 0)
        curve = curve - wing * 3.5
        thick = 1.3 + 0.9 * (1 - (lx / a) ** 2)
        lash = np.clip(1 - np.abs(ly - curve) / thick, 0, 1)
        lash *= np.clip((1.12 - np.abs(lx / a)) * 5, 0, 1) * k
        dark = np.array([0.09, 0.10, 0.16], np.float32)
        roi[..., :3] = roi[..., :3] * (1 - lash[..., None]) + dark * roi[..., 3:4] * lash[..., None]

TBX0, TBY0, TBX1, TBY1 = 300, 270, 760, 940
TB = TORSO[TBY0:TBY1, TBX0:TBX1]
ty_, tx_ = np.mgrid[TBY0:TBY1, TBX0:TBX1].astype(np.float32)
HEADM = np.exp(-(((tx_ - HEAD_C[0]) / 175.0) ** 2 + ((ty_ - (HEAD_C[1] + 30)) / 210.0) ** 2))
HEADM *= np.clip((NECK[1] + 90 - ty_) / 120.0, 0, 1) * 0.6 + 0.4 * np.exp(-((ty_ - HEAD_C[1]) / 260.0) ** 2)
HAIR = np.clip((ty_ - 470) / 120, 0, 1) * np.exp(-((tx_ - 432) / 55.0) ** 2) * np.clip((tx_ < 500), 0, 1)
HAIR2 = np.clip((ty_ - 430) / 80, 0, 1) * np.exp(-((tx_ - 625) / 30.0) ** 2) * np.clip((600 - ty_) / 60, 0, 1)

def torso_frame(tilt, hair_ph, hair_amp, blink_l, blink_r):
    img = TB.copy()
    full = TORSO  # referencia para coordenadas
    # parpadeo/guiño (pintado en coordenadas locales del recorte)
    for e, amt in ((EYE_L, blink_l), (EYE_R, blink_r)):
        e2 = dict(e)
        e2["c"] = (e["c"][0] - TBX0, e["c"][1] - TBY0)
        e2["skin"] = (e["skin"][0] - TBX0, e["skin"][1] - TBY0)
        eye_close(img, e2, amt)
    mx = tx_.copy()
    my = ty_.copy()
    # pelo: ondas suaves que bajan por los mechones
    mx -= hair_amp * HAIR * np.sin(hair_ph - (ty_ - 470) / 90.0) * ((ty_ - 470) / 300.0)
    mx -= hair_amp * 0.6 * HAIR2 * np.sin(hair_ph + 1.3)
    if abs(tilt) > 1e-4:
        th = tilt * HEADM
        dx, dy = mx - NECK[0], my - NECK[1]
        c, s = np.cos(-th), np.sin(-th)
        mx = NECK[0] + c * dx - s * dy
        my = NECK[1] + s * dx + c * dy
    out = cv2.remap(img, mx - TBX0, my - TBY0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out

# ------------------------------------------------------------------ composición de la marioneta
def comp(dst, layer, M, ox=0, oy=0):
    """pega layer (RGBA premultiplicado) transformada por M (3x3, coords de origen con offset ox,oy)"""
    T = M @ M_tr(ox, oy)
    src = cv2.warpAffine(layer, T[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = src[..., 3:4]
    dst[:] = dst * (1 - a) + src[..., :3]

def arm_mats(sh, el, ua_rest, fa_rest, l1, ua, fa):
    Mu = M_rot(ua - ua_rest, *sh)
    nel = (sh[0] + l1 * math.cos(ua), sh[1] + l1 * math.sin(ua))
    Mf = M_tr(nel[0] - el[0], nel[1] - el[1]) @ M_rot(fa - fa_rest, *el)
    return Mu, Mf

def draw_puppet(frame, p):
    """p: dict de pose. Devuelve matriz global (orig->pantalla) para ubicar efectos."""
    G = PLATE @ M_tr(p["tx"], p["ty"]) @ M_sc(p["s"] * p["sx"], p["s"] * p["sy"], *FEET)
    # sombra
    sh_x, sh_y = apply(PLATE @ M_tr(p["tx"], 0) @ M_sc(p["s"], p["s"], *FEET), FEET[0] + 40, FEET[1] + 8)
    k = 1 / (1 + max(0, -p["ty"]) / 60)
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(sh_x), int(sh_y)), (int(190 * p["s"] * k), int(26 * p["s"] * k)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 14)
    frame *= (1 - 0.28 * sh)[..., None]
    body = G @ M_tr(0, p["bob"])
    comp(frame, LEG_L, G @ M_rot(p["aL"], *HIP_L))
    comp(frame, LEG_R, G @ M_rot(p["aR"], *HIP_R))
    MuL, MfL = arm_mats(SH_L, EL_L, UA_L, FA_L, UL_L, p["uaL"], p["faL"])
    MuR, MfR = arm_mats(SH_R, EL_R, UA_R, FA_R, UL_R, p["uaR"], p["faR"])
    comp(frame, ARM_L_UP, body @ MuL)
    comp(frame, ARM_R_UP, body @ MuR)
    tor = torso_frame(p["tilt"], p["hph"], p["hamp"], p["bl"], p["br"])
    comp(frame, tor, body, TBX0, TBY0)
    comp(frame, ARM_L_FO, body @ MfL)
    comp(frame, ARM_R_FO, body @ MfR)
    tipL = apply(body @ MfL, *TIP_L)
    tipR = apply(body @ MfR, *TIP_R)
    # punto de los labios tras la inclinación de cabeza (aprox.)
    lips = apply(body @ M_rot(p["tilt"] * 0.9, *NECK), *LIPS)
    return dict(G=body, tipL=tipL, tipR=tipR, lips=lips)

def rest_pose():
    return dict(tx=0.0, ty=0.0, s=1.0, sx=1.0, sy=1.0, bob=0.0, aL=0.0, aR=0.0,
                uaL=UA_L, faL=FA_L, uaR=UA_R, faR=FA_R, tilt=0.0, hph=0.0, hamp=4.0, bl=0.0, br=0.0)

def hop_curve(t, hops, dur=0.42, height=34):
    """altura (negativa = arriba) y squash para una lista de instantes de salto"""
    y, sx, sy, phase = 0.0, 1.0, 1.0, None
    for i, h0 in enumerate(hops):
        u = (t - h0) / dur
        if -0.25 <= u < 0:                      # agacharse antes
            k = math.sin(math.pi * (u + 0.25) / 0.25 * 0.5)
            sx, sy = 1 + 0.035 * k, 1 - 0.05 * k
        elif 0 <= u <= 1:
            y = -height * math.sin(math.pi * u)
            st = math.sin(math.pi * u)
            sx, sy = 1 - 0.02 * st, 1 + 0.035 * st
            phase = (i, u)
        elif 1 < u <= 1.25:                     # aterrizaje
            k = math.sin(math.pi * (u - 1) / 0.25)
            sx, sy = 1 + 0.04 * k, 1 - 0.055 * k
    return y, sx, sy, phase

def blink_amt(t, times, d=0.16):
    v = 0.0
    for b in times:
        u = (t - b) / d
        if 0 <= u <= 1:
            v = max(v, math.sin(math.pi * u))
    return v

# ------------------------------------------------------------------ efectos
GOLD = np.array([0.55, 0.85, 1.0], np.float32)
PINK = np.array([0.80, 0.62, 1.0], np.float32)
PINK_D = np.array([0.62, 0.38, 0.98], np.float32)
RED = np.array([0.22, 0.18, 0.85], np.float32)

def star(layer, x, y, r, inten, color=GOLD, ang=0.0):
    if r < 0.5 or inten <= 0.01:
        return
    col = tuple(float(c * inten) for c in color)
    for k in range(2):
        a = ang + k * math.pi / 2
        dx, dy = math.cos(a) * r, math.sin(a) * r
        cv2.line(layer, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), col, max(1, int(r / 9)), cv2.LINE_AA)
    cv2.circle(layer, (int(x), int(y)), max(1, int(r / 5)), col, -1, cv2.LINE_AA)

def glow_add(frame, layer, g=7, s=0.9):
    frame += layer + cv2.GaussianBlur(layer, (0, 0), g) * s
    np.clip(frame, 0, 1, out=frame)

def heart_poly(x, y, size, rot=0.0):
    t = np.linspace(0, 2 * np.pi, 80)
    hx = 16 * np.sin(t) ** 3
    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    c, s = math.cos(rot), math.sin(rot)
    return np.stack([(hx * c - hy * s) * size / 32 + x, (hx * s + hy * c) * size / 32 + y], 1).astype(np.int32)

def draw_heart(frame, x, y, size, alpha, rot=0.0, color=PINK):
    if alpha <= 0.01 or size < 2:
        return
    r = int(size * 1.6) + 8
    x0, y0, x1, y1 = max(0, int(x) - r), max(0, int(y) - r), min(W, int(x) + r), min(H, int(y) + r)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    m = np.zeros(roi.shape[:2], np.float32)
    cv2.fillPoly(m, [heart_poly(x - x0, y - y0, size, rot)], 1.0, cv2.LINE_AA)
    g = cv2.GaussianBlur(m, (0, 0), max(1, size * 0.3))[..., None] * color * 0.5 * alpha
    roi += g
    yy = np.arange(roi.shape[0], dtype=np.float32)[:, None, None] + y0
    shade = np.clip(1.15 - (yy - (y - size / 2)) / (size * 1.6), 0.78, 1.15)
    col = np.clip(color * shade, 0, 1)
    a = (m * alpha)[..., None]
    roi[:] = roi * (1 - a) + col * a
    hl = np.zeros_like(m)
    cv2.ellipse(hl, (int(x - x0 - size * 0.22), int(y - y0 - size * 0.12)),
                (max(1, int(size * 0.1)), max(1, int(size * 0.06))), -35, 0, 360, 1.0, -1, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), 1.2)[..., None] * 0.75 * alpha
    roi[:] = roi * (1 - hl) + hl
    np.clip(roi, 0, 1, out=roi)

def tree_twinkles(frame, t, G=None):
    layer = np.zeros_like(frame)
    for (x, y, r, ph, sp) in TWINKLES:
        star(layer, x, y, r, max(0, math.sin(t * sp + ph)) ** 3 * 0.95, GOLD, 0.3)
    glow_add(frame, layer, 6, 0.8)

def P(x, y):
    return apply(PLATE, x, y)

TWINKLES = [(*P(x, y), rng.uniform(7, 15), rng.uniform(0, 6.28), rng.uniform(1.5, 3.0))
            for x, y in [(rng.uniform(150, 880), rng.uniform(260, 1000)) for _ in range(20)]
            + [(rng.uniform(440, 600), rng.uniform(450, 1000)) for _ in range(8)]]
COVER_SPARKS = [(rng.uniform(40, W - 40), rng.uniform(120, H - 120), rng.uniform(10, 24),
                 rng.uniform(0, 6.28), rng.uniform(1.2, 2.6)) for _ in range(40)]
COVER_SPARKS = [s for s in COVER_SPARKS if not (130 < s[0] < 950 and 480 < s[1] < 1560)]
VIG = (1 - 0.15 * np.clip(np.sqrt(((np.arange(W)[None] - W / 2) / W) ** 2 +
                                  ((np.arange(H)[:, None] - H / 2) / H) ** 2) * 1.6, 0, 1) ** 2)[..., None].astype(np.float32)

# ------------------------------------------------------------------ guion
S1_HOPS = [0.55, 1.05, 1.55, 2.05]
S3_HOPS = [8.95, 9.40, 9.85, 10.30]
BLINKS = [0.35, 2.55, 6.0, 9.0, 12.05]
KISS = dict(up=2.75, at=3.15, blow=3.45, down=3.85, rest=4.3)
HEART_UP, HEART_AT = 11.0, 11.45
WINK = (13.15, 13.75)

def pose_at(t):
    p = rest_pose()
    p["hph"] = t * 3.2
    p["bob"] = 2.0 * math.sin(t * 2 * math.pi * 0.9)
    p["tilt"] = math.radians(1.6) * math.sin(t * 1.7)
    if t < 5.0:
        k = sm((t - 0.45) / 2.0)              # se acerca a la cámara
        p["s"] = lerp(0.84, 1.0, k)
        p["ty"] = lerp(-40, 0, k)
        p["tx"] = lerp(30, 0, k)
        y, sx, sy, ph = hop_curve(t, S1_HOPS, 0.4, 30)
        p["ty"] += y
        p["sx"], p["sy"] = sx, sy
        if ph:
            i, u = ph
            sgn = 1 if i % 2 == 0 else -1
            p["aL"] = math.radians(9) * sgn * math.sin(math.pi * u)
            p["aR"] = -p["aL"]
            p["hamp"] = 9
            # brazos se balancean con los pasos
            p["uaL"] = UA_L + math.radians(7) * sgn * math.sin(math.pi * u)
            p["uaR"] = UA_R + math.radians(7) * sgn * math.sin(math.pi * u)
            p["faL"], p["faR"] = FA_L + (p["uaL"] - UA_L) * 1.3, FA_R + (p["uaR"] - UA_R) * 1.3
        # beso
        if t >= KISS["up"]:
            if t < KISS["at"]:
                k = sm((t - KISS["up"]) / (KISS["at"] - KISS["up"]))
                ua, fa = KISS_R
            elif t < KISS["blow"]:
                k, (ua, fa) = 1, KISS_R
            elif t < KISS["down"]:
                k2 = ease_out_back((t - KISS["blow"]) / (KISS["down"] - KISS["blow"]), 1.2)
                ua, fa = angle_lerp(KISS_R[0], BLOW_R[0], k2), angle_lerp(KISS_R[1], BLOW_R[1], k2)
                k = 1
            else:
                k = 1 - sm((t - KISS["down"]) / (KISS["rest"] - KISS["down"]))
                ua, fa = BLOW_R
            p["uaR"] = angle_lerp(UA_R, ua, k)
            p["faR"] = angle_lerp(FA_R, fa, k)
            # ojos cerrados con dulzura mientras besa la mano
            p["bl"] = p["br"] = sm((t - KISS["at"] + 0.1) / 0.12) * (1 - sm((t - KISS["blow"] - 0.05) / 0.12))
            p["tilt"] += math.radians(4) * win(t, KISS["up"], KISS["rest"], 0.35)
    else:
        lt = t
        # entra desde la derecha con saltitos
        k = 1 - (1 - clamp((t - 8.8) / 2.0)) ** 2.2
        p["tx"] = lerp(640, 0, k)
        y, sx, sy, ph = hop_curve(t, S3_HOPS, 0.42, 34)
        p["ty"], p["sx"], p["sy"] = y, sx, sy
        if ph:
            i, u = ph
            sgn = 1 if i % 2 == 0 else -1
            p["aL"] = math.radians(10) * sgn * math.sin(math.pi * u)
            p["aR"] = -p["aL"]
            p["hamp"] = 10
            p["uaL"] = UA_L + math.radians(8) * sgn * math.sin(math.pi * u)
            p["uaR"] = UA_R + math.radians(8) * sgn * math.sin(math.pi * u)
            p["faL"], p["faR"] = FA_L + (p["uaL"] - UA_L) * 1.3, FA_R + (p["uaR"] - UA_R) * 1.3
        # manos a las mejillas: corazones
        k = sm((t - HEART_UP) / (HEART_AT - HEART_UP))
        if k > 0:
            wig = math.radians(3) * math.sin((t - HEART_AT) * 5) * sm((t - HEART_AT) / 0.3)
            p["uaL"] = angle_lerp(p["uaL"], HEART_L[0], k)
            p["faL"] = angle_lerp(p["faL"], HEART_L[1] + wig, k)
            p["uaR"] = angle_lerp(p["uaR"], HEART_R[0], k)
            p["faR"] = angle_lerp(p["faR"], HEART_R[1] - wig, k)
            p["tilt"] = math.radians(6.5) * sm((t - 11.6) / 0.6) + math.radians(1.5) * math.sin(t * 2.2) * k
            p["bob"] = 3.0 * math.sin(t * 2 * math.pi * 0.8)
        # guiño final
        p["br"] = max(p["br"], win(t, WINK[0], WINK[1], 0.1))
    p["bl"] = max(p["bl"], blink_amt(t, BLINKS))
    p["br"] = max(p["br"], blink_amt(t, BLINKS))
    return p

KISS_HEARTS = [dict(dx=rng.uniform(-60, 160), dy=rng.uniform(-220, 60), s=rng.uniform(18, 40),
                    d=rng.uniform(0, 0.35), c=[PINK, PINK_D, RED][i % 3]) for i in range(9)]
S3_HEARTS = [dict(t0=HEART_AT + 0.05 + i * 0.27, side=i % 2, dx=rng.uniform(-30, 50) * (-1 if i % 2 == 0 else 1) + (-150 if i % 2 == 0 else 150),
                  rise=rng.uniform(120, 220), s=rng.uniform(30, 56), rot=rng.uniform(-0.4, 0.4),
                  c=PINK if rng.random() < 0.6 else PINK_D) for i in range(14)]
POPS_S3 = [h["t0"] for h in S3_HEARTS if h["t0"] < DUR - 0.3]

def scene_tree(t):
    frame = BG.copy()
    tree_twinkles(frame, t)
    p = pose_at(t)
    info = draw_puppet(frame, p)
    frame *= VIG
    fx = np.zeros_like(frame)
    if t < 5.0:
        lx, ly = info["lips"]
        # beso: brillo en los labios y lluvia de corazones hacia la cámara
        if KISS["at"] - 0.05 <= t <= KISS["blow"] + 0.2:
            k = win(t, KISS["at"] - 0.05, KISS["blow"] + 0.2, 0.08)
            star(fx, lx, ly, 14 * k, 0.6 * k, GOLD, t * 4)
        if t >= KISS["blow"]:
            u = clamp((t - KISS["blow"]) / 1.3)
            tx, ty = info["tipR"]
            for h in KISS_HEARTS:
                uu = clamp((t - KISS["blow"] - h["d"]) / 1.1)
                if uu <= 0 or uu >= 1:
                    continue
                e = uu ** 0.8
                x = tx + h["dx"] * e * 2.2 + 15 * math.sin(uu * 8 + h["d"] * 9)
                y = ty + h["dy"] * e * 1.6 - 60 * e
                draw_heart(frame, x, y, h["s"] * (0.4 + 1.6 * e), 1 - sm((uu - 0.7) / 0.3), 0.3 * math.sin(uu * 6), h["c"])
            # gran corazón que vuela a la cámara (transición)
            if t > KISS["blow"] + 0.35:
                v = clamp((t - KISS["blow"] - 0.35) / 1.0)
                draw_heart(frame, lerp(tx, W / 2, sm(v)), lerp(ty, H * 0.47, sm(v)), 30 + 140 * v ** 1.5,
                           1 - sm((v - 0.85) / 0.15), 0.0, RED)
            for j in range(12):
                a = j / 12 * 6.283 + 0.4
                d = 30 + 200 * sm(u * 1.5)
                star(fx, tx + math.cos(a) * d, ty + math.sin(a) * d, 15 * (1 - u), (1 - u), GOLD, a)
    else:
        for h in S3_HEARTS:
            u = (t - h["t0"]) / 2.6
            if u <= 0 or u >= 1:
                continue
            bx, by = info["tipL"] if h["side"] == 0 else info["tipR"]
            pop = ease_out_back(u * 2.6 / 0.3, 2.2)
            x = bx + h["dx"] * u + 14 * math.sin(u * 9 + h["t0"])
            y = by - 20 - h["rise"] * u
            draw_heart(frame, x, y, h["s"] * pop, 1 - sm((u - 0.7) / 0.3), h["rot"] + 0.2 * math.sin(u * 7), h["c"])
            if u * 2.6 < 0.35:
                star(fx, x, y, h["s"] * (1 - u * 2.6 / 0.35), 1.0, GOLD, 0.8)
        # corazoncito en cada mano (gesto de corazón)
        k = sm((t - HEART_AT) / 0.25)
        if k > 0:
            for (bx, by) in (info["tipL"], info["tipR"]):
                pul = 1 + 0.12 * math.sin(t * 9)
                draw_heart(frame, bx, by - 6, 30 * k * pul, k, 0, RED)
                star(fx, bx + 22, by - 26, 12 * k * (0.6 + 0.4 * math.sin(t * 7)), k, GOLD, t)
        if WINK[0] <= t <= WINK[1] + 0.3:
            ex, ey = apply(info["G"] @ M_rot(pose_at(t)["tilt"], *NECK), *EYE_R["c"])
            k = win(t, WINK[0], WINK[1] + 0.3, 0.12)
            star(fx, ex + 34, ey - 22, 20 * k, k, GOLD, t * 3)
    glow_add(frame, fx, 7, 0.9)
    return frame

LINES = [  # (y0, y1, x0, x1, t0, t1) en coords de pantalla
    (*[P(0, v)[1] for v in (520, 690)], P(200, 0)[0], P(840, 0)[0], 5.35, 6.15),
    (*[P(0, v)[1] for v in (690, 945)], P(180, 0)[0], P(870, 0)[0], 6.15, 7.15),
    (*[P(0, v)[1] for v in (1005, 1165)], P(160, 0)[0], P(870, 0)[0], 7.25, 7.95),
]
XX = np.arange(W, dtype=np.float32)[None, :]
YY = np.arange(H, dtype=np.float32)[:, None]

def scene_cover(t):
    rev = np.zeros((H, W), np.float32)
    pens = []
    for (y0, y1, x0, x1, t0, t1) in LINES:
        u = clamp((t - t0) / (t1 - t0))
        xe = lerp(x0 - 40, x1 + 40, u)
        band = ((YY >= y0) & (YY < y1)).astype(np.float32)
        rev = np.maximum(rev, band * np.clip((xe - XX + 0.15 * (YY - y0)) / 30.0, 0, 1))
        if 0 < u < 1:
            # punta de 'pluma': el pixel de texto más a la derecha cerca del frente
            col = int(clamp(xe, 0, W - 1))
            seg_ = TXT[int(y0):int(y1), max(0, col - 30):col]
            if seg_.size and seg_.max() > 0.3:
                yy_, xx_ = np.unravel_index(np.argmax(seg_[:, ::-1] > 0.3 if False else seg_), seg_.shape)
                pens.append((max(0, col - 30) + xx_, int(y0) + yy_))
            else:
                pens.append((col, (y0 + y1) / 2))
    a = (TXT * (1 - rev))[..., None]
    frame = COVER * (1 - a) + COVER_BLANK * a
    lt = t - 5.0
    frame = frame * (1.0 + 0.035 * math.sin(lt * 2.0))
    fx = np.zeros_like(frame)
    for (x, y, r, ph, sp) in COVER_SPARKS:
        star(fx, x, y, r * (0.7 + 0.3 * math.sin(lt * 3 + ph)), max(0, math.sin(lt * sp + ph)) ** 2, GOLD, lt * 0.5 + ph)
    for (x, y) in pens:
        star(fx, x, y, 26, 1.0, GOLD, t * 6)
        for j in range(3):
            star(fx, x - 20 - j * 24 + 8 * math.sin(t * 20 + j), y + 10 * math.sin(t * 13 + j * 2), 9 - j * 2, 0.8 - j * 0.2, GOLD, j)
    # destello que recorre el lazo
    bx = P(250 + 520 * clamp((lt - 0.2) / 1.0), 0)[0]
    star(fx, bx, P(0, 300)[1], 32, win(lt, 0.2, 1.2, 0.2), GOLD, lt)
    # brillo final sobre el título completo
    if t > 8.0:
        k = win(t, 8.0, 8.6, 0.2)
        star(fx, P(760, 600)[0], P(0, 600)[1], 40 * k, k, GOLD, t)
        star(fx, P(300, 800)[0], P(0, 800)[1], 30 * k, k, GOLD, t + 1)
    glow_add(frame, fx, 8, 1.0)
    return np.clip(frame, 0, 1)

def heart_mask(cx, cy, size):
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [heart_poly(cx, cy, size)], 1.0, cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), 6)

def render(i):
    t = i / FPS
    if t < 4.55:
        f = scene_tree(t)
        if t < 0.5:   # apertura en iris de corazón
            m = heart_mask(W / 2, H * 0.45, 60 + 3200 * sm(t / 0.5) ** 1.6)
            f = f * m[..., None] + (1 - m[..., None]) * np.array([0.86, 0.93, 0.97], np.float32)
    elif t < 5.25:
        # el corazón del beso se expande y revela la portada
        u = sm((t - 4.55) / 0.7)
        a = scene_tree(t)
        b = scene_cover(t)
        m = heart_mask(W / 2, H * 0.47, 170 + 3600 * u ** 1.7)[..., None]
        f = a * (1 - m) + b * m
        ring = np.zeros_like(f)
        for j in range(16):
            ang = j / 16 * 6.283 + t
            rr = (170 + 3600 * u ** 1.7) * 0.42
            star(ring, W / 2 + math.cos(ang) * rr, H * 0.47 + math.sin(ang) * rr, 16, 1 - u, GOLD, ang)
        glow_add(f, ring, 7, 0.9)
    elif t < 8.75:
        f = scene_cover(t)
    elif t < 9.25:
        # barrido de destellos en diagonal
        u = sm((t - 8.75) / 0.5)
        a = scene_cover(t)
        b = scene_tree(t)
        edge = lerp(-500, W + H * 0.4 + 500, u)
        m = np.clip((edge - (XX + YY * 0.4)) / 120, 0, 1)[..., None]
        f = a * (1 - m) + b * m
        fx = np.zeros_like(f)
        for j in range(22):
            yv = j / 21 * H
            xv = edge - yv * 0.4
            star(fx, xv + 30 * math.sin(j * 1.7 + t * 9), yv, 14 + 8 * math.sin(j), 1.0, GOLD, j)
        glow_add(f, fx, 8, 1.0)
    else:
        f = scene_tree(t)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)

# ------------------------------------------------------------------ audio
def mix(buf, sig, t, pan=0.0):
    s = int(t * SR)
    e = min(buf.shape[0], s + len(sig))
    if e > s and s >= 0:
        l, r = math.sqrt(0.5 * (1 - pan)), math.sqrt(0.5 * (1 + pan))
        buf[s:e, 0] += sig[:e - s] * l
        buf[s:e, 1] += sig[:e - s] * r

def note(nm):
    names = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
    n = names[nm[0]] + (1 if "#" in nm else 0) - (1 if "b" in nm[1:-1] else 0)
    return 440.0 * 2 ** ((n + (int(nm[-1]) - 4) * 12) / 12)

def pluck(f, dur, vol, bright=0.6, decay=0.996):
    """cuerda pulsada Karplus-Strong (timbre de tiple)"""
    n = int(dur * SR)
    Pd = max(2, int(SR / f))
    x = np.zeros(n)
    exc = rng.uniform(-1, 1, Pd)
    exc = lfilter([bright, 1 - bright], [1], exc)
    x[:Pd] = exc
    a = np.zeros(Pd + 2)
    a[0] = 1
    a[Pd] = -decay * 0.5
    a[Pd + 1] = -decay * 0.5
    y = lfilter([1], a, x)
    y *= np.minimum(1, (dur - np.arange(n) / SR) / 0.05)
    return y * vol

def strum(chord, t, buf, vol, down=True, spread=0.012):
    notes = chord if down else chord[::-1]
    for k, nm in enumerate(notes):
        f = note(nm)
        for det in (1.0, 1.003):        # cursos dobles del tiple
            mix(buf, pluck(f * det, 0.9, vol * 0.5, 0.55 if down else 0.75), t + k * spread, pan=-0.25 + 0.15 * k)

def bell(f, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * tt) + 0.45 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-tt * 4)
         + 0.25 * np.sin(2 * np.pi * f * 3.01 * tt) * np.exp(-tt * 7) + 0.1 * np.sin(2 * np.pi * f * 4.2 * tt) * np.exp(-tt * 10))
    return x * np.exp(-tt * 3.0) * vol * np.minimum(1, tt / 0.003)

def noise_burst(dur, vol, hp=True, decay=40.0, band=None):
    n = int(dur * SR)
    nz = rng.standard_normal(n)
    if band:
        lo, hi = band
        from scipy.signal import butter
        b, a = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band")
        nz = lfilter(b, a, nz)
    elif hp:
        nz = np.diff(np.concatenate([[0], nz]))
    tt = np.arange(n) / SR
    return nz * np.exp(-tt * decay) * vol * np.minimum(1, tt / 0.002)

def guacharaca(dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    nz = noise_burst(dur, 1.0, band=(2500, 7000), decay=0.1)
    ratchet = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 70 * tt))
    env = np.sin(np.pi * np.clip(tt / dur, 0, 1))
    return nz * ratchet * env * vol

def drum(f0, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = f0 * (1 + 1.5 * np.exp(-tt * 30))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9) * vol

def pop(f0, f1, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (tt / dur)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / (dur * 0.35)) * vol * np.minimum(1, tt / 0.002)

def build_audio(path):
    L = int((DUR + 0.5) * SR)
    buf = np.zeros((L, 2))
    bpm = 118
    b = 60 / bpm
    t0 = 0.1
    G, D, Em, C, Am = (["G3", "D4", "G4", "B4"], ["A3", "D4", "F#4", "A4"], ["G3", "B3", "E4", "G4"],
                       ["G3", "C4", "E4", "G4"], ["A3", "C4", "E4", "A4"])
    prog = [G, G, D, D, G, G, C, D, G, Em, C, D, G, C, D, G]   # dos tiempos por acorde
    nbars = int((DUR - 0.6) / (2 * b))
    for k in range(nbars):
        ch = prog[k % len(prog)]
        tb = t0 + k * 2 * b
        # rasgueo de tiple: abajo, abajo-arriba (ritmo festivo de aguinaldo)
        strum(ch, tb, buf, 0.10, True)
        strum(ch, tb + b * 0.75, buf, 0.06, False, 0.008)
        strum(ch, tb + b, buf, 0.09, True)
        strum(ch, tb + b * 1.5, buf, 0.06, False, 0.008)
        # bajo / tambora
        mix(buf, drum(70, 0.4, 0.55), tb)
        mix(buf, drum(95, 0.25, 0.3), tb + b * 1.5)
        mix(buf, pluck(note(ch[0][:-1] + "2"), 0.6, 0.35, 0.3, 0.993), tb)
    # maracas (semicorcheas con acentos) y guacharaca en contratiempo
    for k in range(int((DUR - 0.6) / (b / 4))):
        tt = t0 + k * b / 4
        acc = 1.0 if k % 4 == 2 else (0.65 if k % 2 == 0 else 0.4)
        mix(buf, noise_burst(0.07, 0.07 * acc, band=(4000, 10000), decay=55), tt, pan=0.35)
    for k in range(int((DUR - 0.6) / b)):
        mix(buf, guacharaca(b * 0.45, 0.045), t0 + k * b + b * 0.5, pan=-0.35)
    # melodía original de campanitas
    mel = ["D5", "G5", "B5", "A5", "G5", None, "D5", "G5",
           "A5", "B5", "A5", "F#5", "A5", None, "F#5", "A5",
           "B5", "D6", "C6", "B5", "A5", "B5", "G5", None,
           "E5", "G5", "C6", "B5", "A5", "F#5", "D5", "F#5",
           "G5", "B5", "D6", "B5", "E6", "D6", "B5", "G5",
           "C6", "E6", "D6", "C6", "B5", "A5", "B5", "D6",
           "D6", "B5", "G5", "B5", "C6", "A5", "F#5", "A5",
           "G5", "B5", "D6", "G6", None, None, None, None]
    for k, nm in enumerate(mel):
        tt = t0 + k * b / 2
        if nm and tt < DUR - 0.4:
            mix(buf, bell(note(nm), 1.2, 0.11), tt, pan=0.2)
    # ---- efectos sincronizados
    for hl in S1_HOPS + S3_HOPS:
        mix(buf, pop(560, 190, 0.12, 0.35), hl + 0.4 * 0.95 if hl < 5 else hl + 0.42 * 0.95)   # aterrizaje "pop"
        mix(buf, pop(300, 700, 0.08, 0.12), hl)                                                 # despegue
    n = int(0.22 * SR)
    tt = np.arange(n) / SR
    nz = lfilter([0.15], [1, -0.85], rng.standard_normal(n))
    kiss = (nz * 0.9 + np.sin(2 * np.pi * np.cumsum(650 + 500 * tt / 0.22) / SR) * 0.25) * np.exp(-((tt - 0.05) / 0.05) ** 2) * 0.55
    mix(buf, kiss, KISS["at"] + 0.05)
    for j, nm in enumerate(["G6", "B6", "D7", "G7"]):
        mix(buf, bell(note(nm), 0.8, 0.06), KISS["blow"] + j * 0.06)
    for j, nm in enumerate(["G5", "B5", "D6", "G6", "B6", "D7", "G7"]):        # revelado de portada
        mix(buf, bell(note(nm), 1.4, 0.07), 4.6 + j * 0.07)
    for (y0, y1, x0, x1, a, z) in LINES:                                        # escritura: campanitas + roce
        for j in range(int((z - a) / 0.12)):
            mix(buf, bell(note(["D7", "E7", "G7", "A7"][j % 4]), 0.4, 0.025), a + j * 0.12)
        mix(buf, noise_burst(z - a, 0.012, band=(3000, 8000), decay=0.5), a)
    for j, nm in enumerate(["D6", "G6", "B6"]):
        mix(buf, bell(note(nm), 1.0, 0.06), 8.75 + j * 0.08)
    for k, ts in enumerate(POPS_S3):
        mix(buf, pop(950 + 70 * (k % 4), 450, 0.08, 0.2), ts)
    mix(buf, bell(note("E7"), 1.0, 0.09), WINK[0] + 0.05)                     # guiño "ting"
    mix(buf, bell(note("G5"), 2.0, 0.1), DUR - 1.4)
    # reverberación simple
    rev = buf.copy()
    for dly, g in ((0.041, 0.3), (0.067, 0.24), (0.109, 0.19), (0.163, 0.13), (0.233, 0.09)):
        d = int(dly * SR)
        rev[d:, 0] += buf[:-d, 1] * g
        rev[d:, 1] += buf[:-d, 0] * g
    rev = rev[:int(DUR * SR)]
    nf = int(0.7 * SR)
    rev[-nf:] *= np.linspace(1, 0, nf)[:, None]
    rev = np.tanh(rev / np.max(np.abs(rev)) * 1.2) * 0.88
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((rev * 32767).astype(np.int16).tobytes())

if __name__ == "__main__":
    only = os.environ.get("ONLY")
    if os.environ.get("AUDIO_ONLY"):
        build_audio(os.path.join(OUT, "_audio_v2.wav"))
        sys.exit(0)
    idx = [int(v) for v in only.split(",")] if only else range(N)
    for i in idx:
        cv2.imwrite(os.path.join(FRAMES, f"f{i:04d}.png"), render(i))
    if only:
        sys.exit(0)
    wav = os.path.join(OUT, "_audio_v2.wav")
    build_audio(wav)
    mp4 = os.path.join(OUT, "intro_vlogmas_lina_ramos_v2.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(FRAMES, "f%04d.png"), "-i", wav, "-c:v", "libx264", "-preset", "slow",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", mp4], check=True)
    print("OK ->", mp4)
