"""Intro navideña 'Welcome to Vlogmas | Lina Ramos' (9:16, ~17 s).

Genera los fotogramas a partir de las dos ilustraciones originales y una pista
de audio sintetizada (música original + efectos), y los une con ffmpeg.

Uso:  python3 render.py [carpeta_salida]
"""
import math
import os
import subprocess
import sys
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
FRAMES = os.path.join(OUT, "_frames")
os.makedirs(FRAMES, exist_ok=True)

W, H, FPS, DUR = 1080, 1920, 30, 17.0
N = int(DUR * FPS)
SR = 44100
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- utilidades
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)

def ease_out_back(x, s=1.4):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2

def window(t, a, b, fade):
    """1 dentro de [a,b] con rampas suaves de 'fade' segundos."""
    return smooth((t - a) / fade) * smooth((b - t) / fade)

def make_plate(path):
    """Ilustración 2:3 colocada en lienzo 9:16 sin recortar nada.
    El espacio sobrante se rellena con la misma imagen ampliada y desenfocada."""
    img = cv2.imread(path).astype(np.float32) / 255.0
    ih, iw = img.shape[:2]
    s = W / iw
    sharp = cv2.resize(img, (W, int(round(ih * s))), interpolation=cv2.INTER_LANCZOS4)
    sb = H / ih
    bg = cv2.resize(img, (int(round(iw * sb)), H), interpolation=cv2.INTER_AREA)
    x0 = (bg.shape[1] - W) // 2
    bg = cv2.GaussianBlur(bg[:, x0:x0 + W], (0, 0), 28) * 0.92 + 0.06
    plate = bg.copy()
    y0 = (H - sharp.shape[0]) // 2
    # fundido suave del borde superior/inferior de la imagen nítida
    hh = sharp.shape[0]
    a = np.ones((hh, 1, 1), np.float32)
    f = 40
    ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None, None]
    a[:f] = ramp
    a[-f:] = ramp[::-1]
    plate[y0:y0 + hh] = sharp * a + plate[y0:y0 + hh] * (1 - a)
    return plate, s, y0

lina, S1, Y1 = make_plate(os.path.join(HERE, "lina.png"))
cover, _, _ = make_plate(os.path.join(HERE, "portada.png"))

def P(x, y):
    """Coordenadas de la ilustración original (1024x1536) -> lienzo."""
    return x * S1, y * S1 + Y1

HEAD = P(515, 395)
LIPS = P(520, 452)
NECK = P(515, 520)
FEET_Y = P(0, 1450)[1]
CX = P(515, 0)[0]

ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
# máscara suave del cuerpo de Lina: los pies quedan fijos, la cabeza se mueve más
body_x = np.exp(-((xs - CX) / 230.0) ** 2)
body_h = np.clip((FEET_Y - ys) / (FEET_Y - HEAD[1]), 0, 1) ** 1.3
body_top = np.clip((ys - (HEAD[1] - 230)) / 120.0, 0, 1)
BODY = body_x * body_h * body_top
# máscara de la cabeza para la inclinación coqueta
HEADM = np.exp(-(((xs - HEAD[0]) / 190.0) ** 2 + ((ys - (HEAD[1] + 20)) / 230.0) ** 2))
HEADM *= np.clip((ys - (HEAD[1] - 260)) / 120.0, 0, 1)

def animate_lina(sway_px, bounce_px, tilt_deg):
    mx = xs - sway_px * BODY
    my = ys + bounce_px * BODY
    if abs(tilt_deg) > 1e-3:
        th = math.radians(tilt_deg) * HEADM
        dx, dy = xs - NECK[0], ys - NECK[1]
        c, s = np.cos(-th), np.sin(-th)
        rx = NECK[0] + c * dx - s * dy
        ry = NECK[1] + s * dx + c * dy
        mx = mx + (rx - xs)
        my = my + (ry - ys)
    return cv2.remap(lina, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def camera(img, zoom, cx, cy, dx=0.0, dy=0.0, rot=0.0):
    M = cv2.getRotationMatrix2D((cx, cy), rot, zoom)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# ------------------------------------------------------------- efectos 2D
def add_glow(frame, layer, glow=18, strength=0.9):
    """Suma aditiva de una capa (RGB float) con halo."""
    halo = cv2.GaussianBlur(layer, (0, 0), glow)
    return np.clip(frame + layer + halo * strength, 0, 1)

def over(frame, rgb, alpha):
    a = alpha[..., None]
    return frame * (1 - a) + rgb * a

GOLD = np.array([0.55, 0.85, 1.0], np.float32)       # BGR dorado cálido
PINK = np.array([0.80, 0.62, 1.0], np.float32)       # BGR rosa
PINK_D = np.array([0.62, 0.38, 0.98], np.float32)
RED = np.array([0.22, 0.18, 0.85], np.float32)

def star(layer, x, y, r, inten, color=GOLD, ang=0.0):
    if r < 0.5 or inten <= 0.01:
        return
    col = tuple(float(c * inten) for c in color)
    for k in range(2):
        a = ang + k * math.pi / 2
        dx, dy = math.cos(a) * r, math.sin(a) * r
        cv2.line(layer, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), col,
                 max(1, int(r / 9)), cv2.LINE_AA)
    cv2.circle(layer, (int(x), int(y)), max(1, int(r / 5)), col, -1, cv2.LINE_AA)

def heart_poly(x, y, size, rot=0.0):
    t = np.linspace(0, 2 * np.pi, 80)
    hx = 16 * np.sin(t) ** 3
    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    c, s = math.cos(rot), math.sin(rot)
    px = (hx * c - hy * s) * size / 32 + x
    py = (hx * s + hy * c) * size / 32 + y
    return np.stack([px, py], 1).astype(np.int32)

def draw_heart(frame, x, y, size, alpha, rot=0.0, color=PINK, glow=True):
    if alpha <= 0.01 or size < 2:
        return frame
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [heart_poly(x, y, size, rot)], 1.0, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    # degradado: más claro arriba-izquierda
    shade = np.clip(1.15 - (ys - (y - size / 2)) / (size * 1.6), 0.75, 1.15)[..., None]
    col = np.clip(color * shade, 0, 1)
    if glow:
        g = cv2.GaussianBlur(m, (0, 0), size * 0.35)[..., None] * color * 0.55 * alpha
        frame = np.clip(frame + g, 0, 1)
    frame = over(frame, col, m * alpha)
    # brillo blanco
    hl = np.zeros((H, W), np.float32)
    cv2.ellipse(hl, (int(x - size * 0.22), int(y - size * 0.12)),
                (max(1, int(size * 0.1)), max(1, int(size * 0.06))), -35, 0, 360, 1.0, -1, cv2.LINE_AA)
    return over(frame, np.ones(3, np.float32), cv2.GaussianBlur(hl, (0, 0), 1.5) * 0.7 * alpha)

def flash(frame, amount, cx=W / 2, cy=H / 2):
    if amount <= 0:
        return frame
    r = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / (H * 0.75)
    g = np.exp(-r * r * 2.2)[..., None] * np.array([0.82, 0.95, 1.0], np.float32)
    return np.clip(frame + g * amount * 1.2, 0, 1)

def vignette_warm(frame, k=0.18):
    r = np.sqrt(((xs - W / 2) / W) ** 2 + ((ys - H / 2) / H) ** 2)
    return frame * (1 - k * np.clip(r * 1.6, 0, 1) ** 2)[..., None]

VIG = (1 - 0.16 * np.clip(np.sqrt(((xs - W / 2) / W) ** 2 + ((ys - H / 2) / H) ** 2) * 1.6, 0, 1) ** 2)[..., None]

# partículas persistentes
sparkles_cover = [(rng.uniform(60, W - 60), rng.uniform(140, H - 140), rng.uniform(10, 26),
                   rng.uniform(0, 6.28), rng.uniform(1.2, 2.6)) for _ in range(34)]
sparkles_tree = [(*P(rng.uniform(80, 940), rng.uniform(260, 1000)), rng.uniform(7, 16),
                  rng.uniform(0, 6.28), rng.uniform(1.5, 3.0)) for _ in range(22)]
LH, RH = P(300, 960), P(735, 960)     # manos
LC, RC = P(440, 470), P(600, 470)     # mejillas
heart_spawns = []
for i in range(16):
    side = i % 2
    base = (LC if side == 0 else RC) if i < 6 else (LH if side == 0 else RH)
    heart_spawns.append(dict(t0=11.0 + i * 0.32, x=base[0] + (-1 if side == 0 else 1) * rng.uniform(40, 120),
                             y=base[1] + rng.uniform(-30, 30), size=rng.uniform(46, 78),
                             drift=rng.uniform(-35, 35), rise=rng.uniform(110, 190),
                             rot=rng.uniform(-0.35, 0.35), side=side,
                             col=PINK if rng.random() < 0.6 else PINK_D))
POP_TIMES = [h["t0"] for h in heart_spawns]

# ------------------------------------------------------------- escenas
def scene_lina_intro(t):
    sway = 7 * math.sin(t * 2.3)
    # dos pasitos: rebote vertical sincronizado con "pop, pop"
    bounce = 0.0
    for ts in (1.0, 1.65):
        u = (t - ts) / 0.32
        if 0 <= u <= 1:
            bounce += -16 * math.sin(math.pi * u)
    tilt = 2.2 * math.sin(t * 1.6)
    img = animate_lina(sway, bounce, tilt)
    # la cámara se acerca un poco con cada paso
    z = 1.0 + 0.045 * smooth((t - 0.95) / 0.35) + 0.045 * smooth((t - 1.6) / 0.35) + 0.03 * smooth((t - 2.2) / 1.6)
    img = camera(img, z, HEAD[0], HEAD[1] + 260)
    img *= VIG
    # destellos del árbol
    layer = np.zeros_like(img)
    for (x, y, r, ph, sp) in sparkles_tree:
        x2 = (x - HEAD[0]) * z + HEAD[0]
        y2 = (y - HEAD[1] - 260) * z + HEAD[1] + 260
        star(layer, x2, y2, r, max(0, math.sin(t * sp + ph)) ** 3 * 0.9, GOLD, 0.3)
    img = add_glow(img, layer, 6, 0.8)
    # beso: mano a los labios (2.4s) -> corazón rojo que vuela a la cámara
    lx = (LIPS[0] - HEAD[0]) * z + HEAD[0]
    ly = (LIPS[1] - HEAD[1] - 260) * z + HEAD[1] + 260
    if 2.45 <= t <= 2.9:
        k = window(t, 2.45, 2.9, 0.12)
        sl = np.zeros_like(img)
        star(sl, lx, ly, 26 * k, k, GOLD, t * 3)
        img = add_glow(img, sl, 8, 1.0)
    if t >= 2.7:
        u = clamp((t - 2.7) / 1.0)
        e = u ** 1.6
        hx = lx + 60 + 330 * smooth(u * 1.3) + 20 * math.sin(u * 6)
        hy = ly + 10 - 120 * math.sin(u * math.pi * 0.9) + 380 * e
        img = draw_heart(img, hx, hy, 24 + 300 * e, 1.0 - smooth((u - 0.7) / 0.3), 0.25 + 0.15 * math.sin(u * 5), RED)
        bl = np.zeros_like(img)
        for j in range(12):
            a = j / 12 * 6.283 + 0.4
            d = 40 + 260 * smooth(u * 1.4)
            star(bl, lx + math.cos(a) * d, ly + math.sin(a) * d, 16 * (1 - u), (1 - u), GOLD, a)
        img = add_glow(img, bl, 8, 1.0)
    # aparición desde crema
    img = img * smooth(t / 0.6) + (1 - smooth(t / 0.6)) * np.array([0.86, 0.93, 0.97], np.float32)
    return img

def scene_cover(t):
    lt = t - 4.0
    z = 1.0 + 0.055 * smooth(lt / 5.0)
    img = camera(cover, z, W / 2, H / 2)
    # iluminación cálida que "respira"
    img = np.clip(img * (1.0 + 0.04 * math.sin(lt * 2.2)), 0, 1)
    layer = np.zeros_like(img)
    for i, (x, y, r, ph, sp) in enumerate(sparkles_cover):
        # evitar el centro del letrero para no tapar el texto
        if 150 < x < 930 and 520 < y < 1500:
            continue
        star(layer, x, y, r * (0.7 + 0.3 * math.sin(lt * 3 + ph)), max(0, math.sin(lt * sp + ph)) ** 2, GOLD, lt * 0.5 + ph)
    # destello que recorre el lazo
    bx = P(250 + 520 * clamp((lt - 0.4) / 1.2), 300)[0]
    star(layer, bx, P(0, 310)[1], 34, window(lt, 0.4, 1.6, 0.2), GOLD, lt)
    img = add_glow(img, layer, 9, 1.0)
    return img

def scene_lina_hearts(t):
    lt = t - 9.0
    sway = 6 * math.sin(lt * 2.0 + 1.0) - 45 * (1 - ease_out_back(lt / 1.2, 1.0))
    tilt = 5.5 * smooth((lt - 1.4) / 0.8) * (1 + 0.15 * math.sin(lt * 2.4)) - 1.5 * (1 - smooth(lt / 1.0))
    bounce = -6 * math.sin(lt * 3.2) * (1 - smooth((lt - 1.2) / 0.5))
    img = animate_lina(sway, bounce, tilt)
    # entrada coqueta desde un costado
    e = ease_out_back((lt) / 1.1, 1.2)
    dx = (1 - e) * 70
    rot = (1 - e) * -1.5
    z = 1.13 + 0.06 * smooth((lt - 1.0) / 6.0)
    img = camera(img, z, HEAD[0], HEAD[1] + 300, dx, 0, rot)
    img *= VIG
    layer = np.zeros_like(img)
    for (x, y, r, ph, sp) in sparkles_tree:
        x2 = (x - HEAD[0]) * z + HEAD[0] + dx
        y2 = (y - HEAD[1] - 300) * z + HEAD[1] + 300
        star(layer, x2, y2, r, max(0, math.sin(t * sp + ph)) ** 3 * 0.9, GOLD, 0.3)
    img = add_glow(img, layer, 6, 0.8)
    for h in heart_spawns:
        u = (t - h["t0"]) / 3.2
        if u <= 0 or u >= 1:
            continue
        pop = ease_out_back(u * 3.2 / 0.35, 2.0)
        x0 = (h["x"] - HEAD[0]) * z + HEAD[0] + dx
        y0 = (h["y"] - HEAD[1] - 300) * z + HEAD[1] + 300
        x = x0 + h["drift"] * u + 14 * math.sin(u * 9 + h["t0"])
        y = y0 - h["rise"] * u * 1.6
        a = 1 - smooth((u - 0.7) / 0.3)
        img = draw_heart(img, x, y, h["size"] * pop, a, h["rot"] + 0.2 * math.sin(u * 7), h["col"])
        if u * 3.2 < 0.4:
            sl = np.zeros_like(img)
            star(sl, x, y, h["size"] * 0.9 * (1 - u * 3.2 / 0.4), 1.0, GOLD, 0.8)
            img = add_glow(img, sl, 6, 0.9)
    return img

def render(i):
    t = i / FPS
    if t < 4.0:
        img = scene_lina_intro(t)
        img = flash(img, 0.55 * smooth((t - 3.6) / 0.4), LIPS[0], LIPS[1])
    elif t < 9.0:
        img = scene_cover(t)
        img = flash(img, 0.55 * (1 - smooth((t - 4.0) / 0.55)))
        if t > 8.55:
            k = smooth((t - 8.55) / 0.45)
            img = img * (1 - k) + scene_lina_hearts(9.0) * k
            img = flash(img, math.sin(math.pi * k) * 0.45)
    else:
        img = scene_lina_hearts(t)
        if t > DUR - 0.6:
            k = smooth((t - (DUR - 0.6)) / 0.6) * 0.0  # final en pausa (sin fundido)
            img = img * (1 - k)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

# ------------------------------------------------------------- audio
def adsr(n, a, d, s, r):
    env = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    env[:na] = np.linspace(0, 1, na)
    env[na:na + nd] = np.linspace(1, s, nd)
    if nr:
        env[-nr:] *= np.linspace(1, 0, nr)
    return env

def bell(f, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * tt) + 0.45 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-tt * 4)
         + 0.25 * np.sin(2 * np.pi * f * 3.01 * tt) * np.exp(-tt * 7)
         + 0.12 * np.sin(2 * np.pi * f * 4.2 * tt) * np.exp(-tt * 10))
    return x * np.exp(-tt * 3.0) * vol * np.minimum(1, tt / 0.003)

def piano(f, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * f * k * tt) / k ** 1.6 * np.exp(-tt * (1.5 + k * 0.7)) for k in range(1, 7))
    return x * vol * np.minimum(1, tt / 0.006) * np.minimum(1, (dur - tt) / 0.08)

def mix(buf, sig, t):
    s = int(t * SR)
    e = min(len(buf), s + len(sig))
    if e > s:
        buf[s:e] += sig[:e - s]

def note(name):
    names = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
    n = names[name[0]] + (1 if "#" in name else 0)
    octv = int(name[-1])
    return 440.0 * 2 ** ((n + (octv - 4) * 12) / 12)

def pop(f0, f1, dur, vol):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (tt / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-tt / (dur * 0.35)) * vol * np.minimum(1, tt / 0.002)

def build_audio(path):
    L = int((DUR + 0.5) * SR)
    buf = np.zeros(L)
    bpm = 104
    beat = 60 / bpm
    # progresión original: C - Am - F - G  /  C - Em - F - G  (un acorde por compás de 4 tiempos)
    chords = [["C3", "G3", "E4"], ["A2", "E3", "C4"], ["F2", "C3", "A3"], ["G2", "D3", "B3"],
              ["C3", "G3", "E4"], ["E2", "B2", "G3"], ["F2", "C3", "A3"], ["G2", "D3", "B3"],
              ["C3", "G3", "E4"]]
    for ci, ch in enumerate(chords):
        t0 = 0.15 + ci * 4 * beat
        for b in range(4):
            for k, nt in enumerate(ch):
                mix(buf, piano(note(nt), beat * 1.2, 0.07 if b % 2 == 0 else 0.045), t0 + b * beat + k * 0.012)
    # melodía de caja de música (original)
    mel = ["E5", "G5", "C6", "B5", "A5", None, "E5", "A5",
           "C6", "A5", "G5", None, "F5", "A5", "C6", "D6",
           "D6", "C6", "B5", "G5", "E5", "G5", "C6", None,
           "B5", "G5", "E5", "G5", "A5", "F5", "A5", "C6",
           "F5", "A5", "C6", "A5", "D6", "B5", "G5", "B5",
           "E6", None, "C6", "G5", "E5", "G5", "C6", "E6",
           "D6", "C6", "A5", "C6", "B5", "G5", "D6", "B5",
           "C6", "E6", "G6", None, None, None, None, None]
    for k, nt in enumerate(mel):
        t0 = 0.15 + k * beat / 2
        if nt and t0 < DUR - 0.3:
            mix(buf, bell(note(nt), 1.4, 0.16), t0)
    # cascabeles suaves en corcheas
    for k in range(int(DUR / (beat / 2))):
        t0 = 0.15 + k * beat / 2
        n = int(0.09 * SR)
        nz = rng.standard_normal(n)
        nz = np.diff(np.concatenate([[0], nz]))  # paso alto sencillo
        mix(buf, nz * np.exp(-np.arange(n) / SR * 45) * (0.035 if k % 2 else 0.022), t0)
    # efectos sincronizados
    for ts in (1.0, 1.65):                      # pasos "pop, pop"
        mix(buf, pop(520, 180, 0.12, 0.45), ts + 0.02)
        mix(buf, pop(900, 400, 0.05, 0.15), ts + 0.02)
    # beso "mua": ruido filtrado + glide tonal + brillo
    n = int(0.22 * SR)
    tt = np.arange(n) / SR
    nz = rng.standard_normal(n)
    nz = cv2.GaussianBlur(nz.reshape(1, -1).astype(np.float32), (0, 0), 3).ravel()
    kiss = (nz * 0.8 + np.sin(2 * np.pi * np.cumsum(600 + 500 * tt / 0.22) / SR) * 0.25)
    kiss *= np.exp(-((tt - 0.05) / 0.05) ** 2) * 0.5
    mix(buf, kiss, 2.62)
    for j, nt in enumerate(["C7", "E7", "G7", "C8"]):
        mix(buf, bell(note(nt), 0.8, 0.06), 2.75 + j * 0.05)
    # portada: glissando de campanitas
    for j, nt in enumerate(["C6", "E6", "G6", "C7", "E7", "G7", "C8"]):
        mix(buf, bell(note(nt), 1.6, 0.09), 3.85 + j * 0.055)
    mix(buf, bell(note("C5"), 2.5, 0.12), 4.0)
    # regreso a Lina: brillo
    for j, nt in enumerate(["G6", "E6", "C7"]):
        mix(buf, bell(note(nt), 1.0, 0.06), 8.75 + j * 0.07)
    # pops de los corazones
    for k, ts in enumerate(POP_TIMES):
        if ts < DUR - 0.2:
            mix(buf, pop(900 + 60 * (k % 4), 420, 0.08, 0.22), ts)
    # final: campanita
    mix(buf, bell(note("C6"), 2.0, 0.1), DUR - 1.6)
    # reverb sencilla (ecos)
    rev = buf.copy()
    for dly, g in ((0.043, 0.35), (0.071, 0.28), (0.113, 0.22), (0.167, 0.16), (0.241, 0.11)):
        d = int(dly * SR)
        rev[d:] += buf[:-d] * g
    rev = rev[:int(DUR * SR)]
    fade = np.ones_like(rev)
    nf = int(0.8 * SR)
    fade[-nf:] = np.linspace(1, 0, nf)
    rev *= fade
    rev = rev / np.max(np.abs(rev)) * 0.85
    st = np.stack([rev, np.roll(rev, 180) * 0.97], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())

if __name__ == "__main__":
    only = os.environ.get("ONLY")
    idx = [int(v) for v in only.split(",")] if only else range(N)
    for i in idx:
        cv2.imwrite(os.path.join(FRAMES, f"f{i:04d}.png"), render(i))
    if only:
        sys.exit(0)
    wav = os.path.join(OUT, "_audio.wav")
    build_audio(wav)
    mp4 = os.path.join(OUT, "intro_vlogmas_lina_ramos.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(FRAMES, "f%04d.png"), "-i", wav, "-c:v", "libx264", "-preset", "slow",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", mp4], check=True)
    print("OK ->", mp4)
