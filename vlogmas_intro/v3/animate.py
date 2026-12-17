"""Intro 'Welcome to Vlogmas | Lina Ramos' v3 (9:16, 15 s) — animación suave.

A diferencia de la v2 (piezas rígidas = efecto marioneta), aquí Lina es UNA sola
capa que se deforma con campos de desplazamiento suaves: hombros, brazos,
piernas, cabeza y pelo se doblan de forma gradual desde cada articulación, sin
cortes ni partes separadas. Los movimientos son pequeños y naturales.

Reutiliza los recursos y el audio de ../v2 (fondo reconstruido, máscara, efectos).
Uso: python3 animate.py [carpeta_salida]      ONLY=0,30 python3 animate.py  (pruebas)
"""
import math
import os
import subprocess
import sys
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "v2")
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
sys.path.insert(0, V2)
_argv = sys.argv
sys.argv = [sys.argv[0], OUT]
import animate as v2  # noqa: E402  (fondo, portada, efectos, sintetizador)
sys.argv = _argv

FRAMES = os.path.join(OUT, "_frames_v3")
os.makedirs(FRAMES, exist_ok=True)
W, H, FPS, DUR, SR = v2.W, v2.H, v2.FPS, 15.0, v2.SR
N = int(DUR * FPS)
rng = np.random.default_rng(23)
clamp, sm, lerp, win = v2.clamp, v2.sm, v2.lerp, v2.win
GOLD, PINK, PINK_D, RED = v2.GOLD, v2.PINK, v2.PINK_D, v2.RED

# ------------------------------------------------------------- personaje en una sola capa
src = cv2.imread(os.path.join(HERE, "..", "lina.png")).astype(np.float32) / 255
m = cv2.imread(os.path.join(V2, "mask.png"), 0).astype(np.float32) / 255
hb = (m > 0.3).astype(np.uint8)
ff = hb.copy()
cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
m[ff == 0] = 1.0                                   # rellena huecos internos de la silueta
CH = np.dstack([src * m[..., None], m]).astype(np.float32)   # RGBA premultiplicado
CH_H, CH_W = CH.shape[:2]
# recorte de trabajo (acelera)
BX0, BY0, BX1, BY1 = 180, 270, 860, 1536
CHB = CH[BY0:BY1, BX0:BX1].copy()
gy, gx = np.mgrid[BY0:BY1, BX0:BX1].astype(np.float32)

def poly(pts, blur):
    k = np.zeros((CH_H, CH_W), np.float32)
    cv2.fillPoly(k, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    k = cv2.GaussianBlur(k, (0, 0), blur)
    return k[BY0:BY1, BX0:BX1]

SH_L, EL_L = (384, 650), (350, 772)
SH_R, EL_R = (655, 640), (692, 772)
HIP_L, HIP_R = (455, 925), (585, 925)
NECK, HEAD_C, LIPS, FEET = (528, 515), (515, 400), (520, 457), (445, 1485)

ARM_L = poly([(270, 585), (393, 585), (393, 785), (398, 800), (384, 860), (370, 912), (352, 1025),
              (205, 1025), (225, 880), (262, 700)], 9)
ARM_R = poly([(642, 585), (705, 565), (758, 700), (786, 880), (818, 1025), (688, 1025),
              (680, 915), (662, 832), (640, 705), (633, 615)], 9)

def along(sh, el, start, length):
    d = np.array(el, np.float32) - np.array(sh, np.float32)
    d /= np.linalg.norm(d)
    proj = (gx - sh[0]) * d[0] + (gy - sh[1]) * d[1]
    return np.clip((proj - start) / length, 0, 1)

# pesos suaves: el giro del brazo nace gradualmente en el hombro y se completa en el codo
W_ARM_L = ARM_L * along(SH_L, EL_L, -10, 110) ** 1.2
W_ARM_R = ARM_R * along(SH_R, EL_R, -10, 110) ** 1.2
W_FORE_L = ARM_L * along(SH_L, EL_L, 105, 70)
W_FORE_R = ARM_R * along(SH_R, EL_R, 105, 70)
W_SHOULD = np.clip(ARM_L + ARM_R, 0, 1) * 0.0 + \
    np.exp(-((gy - 625) / 70.0) ** 2) * np.clip(1 - np.abs(gx - 520) / 260, 0, 1) * 0.5 + \
    np.clip(ARM_L + ARM_R, 0, 1) * 0.5 * np.clip((1000 - gy) / 200, 0, 1)
split = [(523, 860), (515, 960), (505, 1060), (490, 1150), (466, 1260), (442, 1390), (432, 1536)]
LEG_L = poly([(150, 880)] + split + [(150, 1536)], 10)
LEG_R = poly([(523, 860), (950, 860), (950, 1536)] + split[::-1][:-1], 10)
legramp = np.clip((gy - 900) / 160, 0, 1)
W_LEG_L, W_LEG_R = LEG_L * legramp, LEG_R * legramp
W_FOOT_L = LEG_L * np.clip((gy - 1150) / 260, 0, 1)
W_FOOT_R = LEG_R * np.clip((gy - 1150) / 260, 0, 1)
W_HEAD = np.exp(-(((gx - HEAD_C[0]) / 180.0) ** 2 + ((gy - (HEAD_C[1] + 20)) / 200.0) ** 2))
W_HEAD *= np.clip((NECK[1] + 70 - gy) / 110.0, 0, 1)
W_HAIR = np.clip((gy - 470) / 120, 0, 1) * np.exp(-((gx - 432) / 55.0) ** 2) * (gx < 500)
W_HAIR2 = np.clip((gy - 430) / 80, 0, 1) * np.exp(-((gx - 625) / 30.0) ** 2) * np.clip((600 - gy) / 60, 0, 1)
W_UPPER = np.clip((1000 - gy) / 500, 0, 1)        # torso superior (respiración / balanceo)

def rot_disp(theta, pv, w):
    if abs(theta) < 1e-5:
        return 0.0, 0.0
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = gx - pv[0], gy - pv[1]
    return w * (c * dx - s * dy - dx), w * (s * dx + c * dy - dy)

def deform(p):
    """campo de desplazamiento hacia adelante D (en el recorte), luego se invierte."""
    Dx = np.zeros_like(gx)
    Dy = np.zeros_like(gy)
    for th, pv, w in ((p["armL"], SH_L, W_ARM_L), (p["armR"], SH_R, W_ARM_R),
                      (p["foreL"], EL_L, W_FORE_L), (p["foreR"], EL_R, W_FORE_R),
                      (p["legL"], HIP_L, W_LEG_L), (p["legR"], HIP_R, W_LEG_R),
                      (p["tilt"], NECK, W_HEAD)):
        a, b = rot_disp(th, pv, w)
        Dx += a
        Dy += b
    Dy += -p["liftL"] * W_FOOT_L - p["liftR"] * W_FOOT_R
    Dy += -p["shrug"] * W_SHOULD
    Dy += p["breath"] * W_UPPER * (gy - 1000) / 500
    Dx += p["hamp"] * W_HAIR * np.sin(p["hph"] - (gy - 470) / 90.0) * ((gy - 470) / 300.0)
    Dx += p["hamp"] * 0.6 * W_HAIR2 * math.sin(p["hph"] + 1.3)
    Dx = cv2.GaussianBlur(Dx, (0, 0), 3)
    Dy = cv2.GaussianBlur(Dy, (0, 0), 3)
    # inversión por punto fijo: s = p - D(s)
    sx, sy = gx.copy(), gy.copy()
    for _ in range(3):
        dx = cv2.remap(Dx, sx - BX0, sy - BY0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy = cv2.remap(Dy, sx - BX0, sy - BY0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sx, sy = gx - dx, gy - dy
    return sx - BX0, sy - BY0

def character(p):
    img = CHB.copy()
    for e, amt in ((v2.EYE_L, p["bl"]), (v2.EYE_R, p["br"])):
        e2 = dict(e)
        e2["c"] = (e["c"][0] - BX0, e["c"][1] - BY0)
        e2["skin"] = (e["skin"][0] - BX0, e["skin"][1] - BY0)
        v2.eye_close(img, e2, amt)
    mx, my = deform(p)
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def place(frame, layer, p):
    """coloca la capa (recorte) en pantalla con escala/posición/leve inclinación global"""
    G = v2.PLATE @ v2.M_tr(p["tx"], p["ty"]) @ v2.M_rot(p["lean"], *FEET) @ v2.M_sc(p["s"], p["s"], *FEET) @ v2.M_tr(BX0, BY0)
    out = cv2.warpAffine(layer, G[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    np.clip(out, 0, 1, out=out)
    frame[:] = frame * (1 - out[..., 3:4]) + out[..., :3]
    return G @ v2.M_tr(-BX0, -BY0)

def shadow(frame, p):
    G = v2.PLATE @ v2.M_tr(p["tx"], 0) @ v2.M_sc(p["s"], p["s"], *FEET)
    x, y = v2.apply(G, FEET[0] + 45, FEET[1] + 2)
    sh = np.zeros((H, W), np.float32)
    cv2.ellipse(sh, (int(x), int(y)), (int(200 * p["s"]), int(24 * p["s"])), 0, 0, 360, 1, -1, cv2.LINE_AA)
    frame *= (1 - 0.22 * cv2.GaussianBlur(sh, (0, 0), 14))[..., None]

# ------------------------------------------------------------- guion de movimiento
STEPS1 = [0.55, 1.10, 1.65, 2.20]          # pasitos escena 1 (contacto de cada pie)
STEPS3 = [9.25, 9.80]                      # dos pasitos al regresar
STEP_D = 0.55
KISS = (2.95, 4.25)                        # inclina cabeza, cierra ojos, beso
KISS_PEAK = 3.45
HEARTS3 = 10.6
WINK = (12.7, 13.3)
BLINKS = [0.3, 2.6, 6.2, 9.1, 11.5, 14.2]

def ease_io(x):
    x = clamp(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)

def blink(t, times, d=0.18):
    v = 0.0
    for b in times:
        u = (t - b) / d
        if 0 <= u <= 1:
            v = max(v, math.sin(math.pi * u) ** 0.8)
    return v

def steps_state(t, steps):
    """pierna levantada, balanceo de brazos opuesto y rebote suave del cuerpo"""
    st = dict(liftL=0.0, liftR=0.0, legL=0.0, legR=0.0, arm=0.0, bob=0.0, lean=0.0)
    for i, s0 in enumerate(steps):
        u = (t - s0) / STEP_D
        if 0 <= u <= 1:
            k = math.sin(math.pi * u)                 # 0 -> 1 -> 0
            side = 1 if i % 2 == 0 else -1           # alterna pie izquierdo / derecho
            if side > 0:
                st["liftL"] = 13 * k
                st["legL"] = math.radians(2.2) * k
            else:
                st["liftR"] = 13 * k
                st["legR"] = -math.radians(2.2) * k
            st["arm"] = side * math.radians(3.2) * math.sin(math.pi * u)
            st["bob"] = -5 * k
            st["lean"] = -side * math.radians(0.9) * k   # traslada el peso al pie de apoyo
    return st

def pose(t):
    p = dict(tx=0.0, ty=0.0, s=1.0, lean=0.0, armL=0.0, armR=0.0, foreL=0.0, foreR=0.0,
             legL=0.0, legR=0.0, liftL=0.0, liftR=0.0, tilt=0.0, shrug=0.0, breath=0.0,
             hph=t * 2.6, hamp=3.5, bl=0.0, br=0.0)
    # vida constante: respiración, leve balanceo de cabeza, brazos relajados
    p["breath"] = 2.2 * math.sin(t * 2 * math.pi * 0.42)
    p["tilt"] = math.radians(1.4) * math.sin(t * 1.3)
    idle = math.sin(t * 1.9)
    p["armL"] = math.radians(1.0) * idle
    p["armR"] = -math.radians(1.0) * idle
    p["foreL"] = math.radians(1.2) * math.sin(t * 1.9 - 0.6)
    p["foreR"] = -math.radians(1.2) * math.sin(t * 1.9 - 0.6)
    p["lean"] = math.radians(0.5) * math.sin(t * 0.9)
    if t < 5.0:
        k = ease_io((t - 0.4) / 2.5)               # se acerca con pasitos
        p["s"] = lerp(0.88, 1.0, k)
        p["ty"] = lerp(-28, 0, k)
        st = steps_state(t, STEPS1)
        steps = STEPS1
    else:
        k = ease_io((t - 9.0) / 1.4)
        p["s"] = lerp(0.95, 1.0, k)
        p["ty"] = lerp(-12, 0, k)
        st = steps_state(t, STEPS3)
        steps = STEPS3
    p["liftL"], p["liftR"], p["legL"], p["legR"] = st["liftL"], st["liftR"], st["legL"], st["legR"]
    p["armL"] += st["arm"]
    p["armR"] += st["arm"]
    p["foreL"] += st["arm"] * 0.6
    p["foreR"] += st["arm"] * 0.6
    p["ty"] += st["bob"]
    p["lean"] += st["lean"]
    p["hamp"] += 4 * abs(st["bob"]) / 5
    # beso: hombros arriba con ternura, cabeza inclinada, ojos cerrados
    kk = win(t, KISS[0], KISS[1], 0.45)
    if kk > 0:
        p["tilt"] += math.radians(5.5) * kk
        p["shrug"] = 7 * win(t, KISS[0] + 0.1, KISS[1] - 0.1, 0.3)
        p["lean"] += math.radians(1.2) * kk
        p["s"] *= 1 + 0.012 * win(t, KISS_PEAK - 0.25, KISS_PEAK + 0.35, 0.2)   # leve "mua" hacia la cámara
        e = win(t, KISS_PEAK - 0.2, KISS_PEAK + 0.45, 0.12)
        p["bl"] = p["br"] = e
    # escena 3: hombritos coquetos, cabeza ladeada, brazos se abren un poquito
    if t >= HEARTS3 - 0.5:
        k3 = ease_io((t - (HEARTS3 - 0.5)) / 1.0)
        p["tilt"] += math.radians(4.5) * k3
        p["shrug"] += 6 * k3 * (0.6 + 0.4 * math.sin((t - HEARTS3) * 2.2))
        p["armL"] += math.radians(4.0) * k3
        p["armR"] -= math.radians(4.0) * k3
        p["foreL"] += math.radians(3.0) * k3
        p["foreR"] -= math.radians(3.0) * k3
        p["br"] = max(p["br"], win(t, WINK[0], WINK[1], 0.12))
    b = blink(t, BLINKS)
    p["bl"] = max(p["bl"], b)
    p["br"] = max(p["br"], b)
    return p

# ------------------------------------------------------------- escenas
KISS_HEARTS = [dict(dx=rng.uniform(-90, 190), dy=rng.uniform(-260, 40), s=rng.uniform(28, 52),
                    d=rng.uniform(0, 0.45), c=[PINK, PINK_D, RED][i % 3]) for i in range(9)]
S3_HEARTS = []
for i in range(18):
    side = -1 if i % 2 == 0 else 1
    S3_HEARTS.append(dict(t0=HEARTS3 + i * 0.22, x=v2.P(515 + side * rng.uniform(170, 330), 0)[0],
                          y=v2.P(0, rng.uniform(560, 900))[1], rise=rng.uniform(160, 300),
                          s=rng.uniform(34, 62), rot=rng.uniform(-0.4, 0.4), dr=rng.uniform(-30, 30),
                          c=PINK if rng.random() < 0.65 else PINK_D))

def scene_tree(t, fx_on=True):
    frame = v2.BG.copy()
    v2.tree_twinkles(frame, t)
    p = pose(t)
    shadow(frame, p)
    G = place(frame, character(p), p)
    frame *= v2.VIG
    if not fx_on:
        return frame
    fx = np.zeros_like(frame)
    lx, ly = v2.apply(G @ v2.M_rot(p["tilt"] * 0.9, *NECK), *LIPS)
    if t < 5.0:
        g = win(t, KISS_PEAK - 0.1, KISS_PEAK + 0.35, 0.1)
        if g > 0:
            v2.star(fx, lx, ly, 12 * g, 0.55 * g, GOLD, t * 4)
        for h in KISS_HEARTS:
            u = clamp((t - KISS_PEAK - 0.1 - h["d"]) / 1.2)
            if 0 < u < 1:
                e = ease_io(u)
                x = lx + 30 + h["dx"] * e * 1.6 + 12 * math.sin(u * 7 + h["d"] * 9)
                y = ly + h["dy"] * e * 1.4 - 50 * e
                v2.draw_heart(frame, x, y, h["s"] * (0.35 + 1.2 * e), 1 - sm((u - 0.7) / 0.3), 0.25 * math.sin(u * 5), h["c"])
    else:
        for h in S3_HEARTS:
            u = (t - h["t0"]) / 3.0
            if 0 < u < 1:
                pop = v2.ease_out_back(u * 3.0 / 0.35, 1.8)
                x = h["x"] + h["dr"] * u + 16 * math.sin(u * 8 + h["t0"])
                y = h["y"] - h["rise"] * u
                v2.draw_heart(frame, x, y, h["s"] * pop, 1 - sm((u - 0.72) / 0.28), h["rot"] + 0.2 * math.sin(u * 6), h["c"])
                if u * 3.0 < 0.3:
                    v2.star(fx, x, y, h["s"] * 0.7 * (1 - u * 3.0 / 0.3), 0.8, GOLD, 0.8)
        if WINK[0] <= t <= WINK[1] + 0.3:
            ex, ey = v2.apply(G @ v2.M_rot(p["tilt"], *NECK), *v2.EYE_R["c"])
            k = win(t, WINK[0], WINK[1] + 0.3, 0.12)
            v2.star(fx, ex + 32, ey - 20, 16 * k, 0.8 * k, GOLD, t * 3)
    v2.glow_add(frame, fx, 7, 0.9)
    return frame

def scene_cover(t):
    lt = t - 5.0
    frame = v2.COVER * (1.0 + 0.025 * math.sin(lt * 1.8))
    fx = np.zeros_like(frame)
    for (x, y, r, ph, sp) in v2.COVER_SPARKS:
        v2.star(fx, x, y, r * (0.7 + 0.3 * math.sin(lt * 3 + ph)), max(0, math.sin(lt * sp + ph)) ** 2 * 0.9, GOLD, lt * 0.5 + ph)
    bx = v2.P(250 + 520 * clamp((lt - 0.4) / 1.2), 0)[0]
    v2.star(fx, bx, v2.P(0, 300)[1], 28, win(lt, 0.4, 1.6, 0.25) * 0.9, GOLD, lt)
    v2.glow_add(frame, fx, 8, 1.0)
    return np.clip(frame, 0, 1)

XX = np.arange(W, dtype=np.float32)[None, :]
YY = np.arange(H, dtype=np.float32)[:, None]
DUST = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(8, 26), rng.uniform(0, 6.28)) for _ in range(90)]

def sparkle_transition(a, b, u, t):
    """disolución con polvo dorado: brillo cálido en el centro + destellos que giran"""
    k = ease_io(u)
    r = np.sqrt((XX - W / 2) ** 2 + ((YY - H * 0.48) * 0.62) ** 2)
    radius = lerp(-200, 1500, k)
    m = np.clip((radius - r) / 260, 0, 1)[..., None]
    f = a * (1 - m) + b * m
    glow = math.sin(math.pi * k)
    f = np.clip(f + glow * 0.22 * np.exp(-(r / 700) ** 2)[..., None] * np.array([0.75, 0.92, 1.0], np.float32), 0, 1)
    fx = np.zeros_like(f)
    for (ux, uy, sz, ph) in DUST:
        ang = ph + k * 2.2
        rr = lerp(80, 1100, k) * (0.35 + 0.65 * ux)
        x = W / 2 + math.cos(ang) * rr
        y = H * 0.48 + math.sin(ang) * rr * 1.5
        v2.star(fx, x, y, sz * glow, glow * (0.6 + 0.4 * math.sin(t * 9 + ph)), GOLD, ang)
    v2.glow_add(f, fx, 7, 0.9)
    return f

CREAM = np.array([0.86, 0.93, 0.97], np.float32)

def render(i):
    t = i / FPS
    if t < 4.35:
        f = scene_tree(t)
        if t < 0.6:
            f = sparkle_transition(np.ones_like(f) * CREAM, f, t / 0.6, t)
    elif t < 5.15:
        f = sparkle_transition(scene_tree(t), scene_cover(t), (t - 4.35) / 0.8, t)
    elif t < 8.6:
        f = scene_cover(t)
    elif t < 9.4:
        f = sparkle_transition(scene_cover(t), scene_tree(t), (t - 8.6) / 0.8, t)
    else:
        f = scene_tree(t)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)

# ------------------------------------------------------------- audio (instrumentos de la v2)
def build_audio(path):
    mix, note, bell, pop = v2.mix, v2.note, v2.bell, v2.pop
    L = int((DUR + 0.5) * SR)
    buf = np.zeros((L, 2))
    bpm = 112
    b = 60 / bpm
    t0 = 0.1
    G, D, Em, C = (["G3", "D4", "G4", "B4"], ["A3", "D4", "F#4", "A4"], ["G3", "B3", "E4", "G4"], ["G3", "C4", "E4", "G4"])
    prog = [G, G, D, D, G, G, C, D, G, Em, C, D, G, C, D, G]
    for k in range(int((DUR - 0.6) / (2 * b))):
        ch = prog[k % len(prog)]
        tb = t0 + k * 2 * b
        v2.strum(ch, tb, buf, 0.085, True)
        v2.strum(ch, tb + b * 0.75, buf, 0.05, False, 0.008)
        v2.strum(ch, tb + b, buf, 0.075, True)
        v2.strum(ch, tb + b * 1.5, buf, 0.05, False, 0.008)
        mix(buf, v2.drum(70, 0.4, 0.38), tb)
        mix(buf, v2.drum(95, 0.25, 0.2), tb + b * 1.5)
        mix(buf, v2.pluck(note(ch[0][:-1] + "2"), 0.6, 0.28, 0.3, 0.993), tb)
    for k in range(int((DUR - 0.6) / (b / 4))):
        acc = 1.0 if k % 4 == 2 else (0.6 if k % 2 == 0 else 0.35)
        mix(buf, v2.noise_burst(0.06, 0.05 * acc, band=(4000, 10000), decay=60), t0 + k * b / 4, pan=0.35)
    for k in range(int((DUR - 0.6) / b)):
        mix(buf, v2.guacharaca(b * 0.45, 0.03), t0 + k * b + b * 0.5, pan=-0.35)
    mel = ["D5", "G5", "B5", "A5", "G5", None, "D5", "G5", "A5", "B5", "A5", "F#5", "A5", None, "F#5", "A5",
           "B5", "D6", "C6", "B5", "A5", "B5", "G5", None, "E5", "G5", "C6", "B5", "A5", "F#5", "D5", "F#5",
           "G5", "B5", "D6", "B5", "E6", "D6", "B5", "G5", "C6", "E6", "D6", "C6", "B5", "A5", "B5", "D6",
           "D6", "B5", "G5", "B5", "C6", "A5", "F#5", "A5", "G5", "B5", "D6", "G6", None, None, None, None]
    for k, nm in enumerate(mel):
        tt = t0 + k * b / 2
        if nm and tt < DUR - 0.4:
            mix(buf, bell(note(nm), 1.2, 0.1), tt, pan=0.2)
    # pasos: toquecitos suaves de pantufla
    for s0 in STEPS1 + STEPS3:
        mix(buf, pop(420, 160, 0.1, 0.22), s0 + STEP_D * 0.92)
        mix(buf, v2.noise_burst(0.05, 0.05, band=(800, 3000), decay=70), s0 + STEP_D * 0.92)
    n = int(0.22 * SR)
    tt = np.arange(n) / SR
    from scipy.signal import lfilter
    nz = lfilter([0.15], [1, -0.85], rng.standard_normal(n))
    kiss = (nz * 0.9 + np.sin(2 * np.pi * np.cumsum(650 + 500 * tt / 0.22) / SR) * 0.22) * np.exp(-((tt - 0.05) / 0.05) ** 2) * 0.45
    mix(buf, kiss, KISS_PEAK - 0.05)
    for j, nm in enumerate(["G6", "B6", "D7"]):
        mix(buf, bell(note(nm), 0.8, 0.05), KISS_PEAK + 0.15 + j * 0.07)
    for start in (0.0, 4.35, 8.6):
        for j, nm in enumerate(["D6", "G6", "B6", "D7", "G7"]):
            mix(buf, bell(note(nm), 1.3, 0.055), start + 0.1 + j * 0.08)
    for k, h in enumerate(S3_HEARTS):
        if h["t0"] < DUR - 0.3:
            mix(buf, pop(900 + 60 * (k % 4), 480, 0.07, 0.12), h["t0"])
    mix(buf, bell(note("E7"), 1.0, 0.07), WINK[0] + 0.05)
    mix(buf, bell(note("G5"), 2.0, 0.09), DUR - 1.4)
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
    idx = [int(v) for v in only.split(",")] if only else range(N)
    for i in idx:
        cv2.imwrite(os.path.join(FRAMES, f"f{i:04d}.png"), render(i))
    if only:
        sys.exit(0)
    wav = os.path.join(OUT, "_audio_v3.wav")
    build_audio(wav)
    mp4 = os.path.join(OUT, "intro_vlogmas_lina_ramos_v3.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(FRAMES, "f%04d.png"), "-i", wav, "-c:v", "libx264", "-preset", "slow",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", mp4], check=True)
    print("OK ->", mp4)
