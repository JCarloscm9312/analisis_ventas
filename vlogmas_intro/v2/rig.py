"""Construye la 'marioneta' de Lina: separa la ilustración en capas articuladas
(piernas, brazo/antebrazo, torso+cabeza) y el fondo sin ella.

Entradas: ../lina.png, ../portada.png, mask.png (silueta), bg_clean.png (fondo sin Lina)
Salida:   carpeta parts/ con PNG RGBA por pieza y portada sin texto.
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "parts")
os.makedirs(OUT, exist_ok=True)

im = cv2.imread(os.path.join(HERE, "..", "lina.png"))
H, W = im.shape[:2]
m = cv2.imread(os.path.join(HERE, "mask.png"), 0).astype(np.float32) / 255

# rellenar agujeros internos de la silueta (estampados que el recorte confundió)
b = (m > 0.3).astype(np.uint8)
ff = b.copy()
cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 1)
holes = (ff == 0)
m[holes] = 1.0

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

def poly_mask(pts, feather=1.5):
    k = np.zeros((H, W), np.float32)
    cv2.fillPoly(k, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    return cv2.GaussianBlur(k, (0, 0), feather) if feather else k

# --- regiones -------------------------------------------------------------
LA = poly_mask([(280, 585), (393, 585), (393, 785), (398, 800), (384, 860), (370, 912),
                (352, 1015), (220, 1015), (238, 880), (270, 700)])
RA = poly_mask([(642, 585), (705, 570), (750, 700), (776, 880), (806, 1015), (688, 1015),
                (680, 915), (662, 832), (640, 705), (633, 615)])
split = [(523, 860), (515, 960), (505, 1060), (490, 1150), (466, 1260), (442, 1390), (432, 1536)]
LEG_L = poly_mask([(200, 880)] + split + [(200, 1536)])
LEG_R = poly_mask(split + [(900, 1536), (900, 880)][::-1][::-1])
LEG_R = poly_mask([(523, 860), (900, 860), (900, 1536)] + split[::-1][:-1])
below = np.clip((yy - 880) / 6, 0, 1)
LEG_L *= below
LEG_R *= below
# torso = todo lo demás (incluye el dobladillo de la camisa, que tapa la cintura)
hem = np.clip((915 - yy) / 6, 0, 1)

# antebrazo vs brazo: corte perpendicular al eje en el codo
def split_arm(region, sh, el):
    d = np.array(el, np.float32) - np.array(sh, np.float32)
    d /= np.linalg.norm(d)
    proj = (xx - el[0]) * d[0] + (yy - el[1]) * d[1]
    fore = region * np.clip((proj + 6) / 12, 0, 1)                 # desde el codo
    upper = region * np.clip((12 - proj) / 12, 0, 1)               # hasta un poco pasado el codo
    return upper, fore

SH_L, EL_L, TIP_L = (384, 650), (350, 772), (285, 992)
SH_R, EL_R, TIP_R = (655, 640), (692, 772), (760, 992)
LAu, LAf = split_arm(LA, SH_L, EL_L)
RAu, RAf = split_arm(RA, SH_R, EL_R)

arms_all = np.clip(LA + RA, 0, 1)
torso = m * np.clip(1 - arms_all, 0, 1) * np.clip(1 - np.maximum(LEG_L, LEG_R) * (1 - hem), 0, 1)
# el torso incluye todo por encima del dobladillo
torso = np.where(yy < 880, m * (1 - arms_all), torso)

def save(name, alpha, rgb=im):
    a = np.clip(alpha, 0, 1)
    out = np.dstack([rgb, (a * 255).astype(np.uint8)])
    cv2.imwrite(os.path.join(OUT, name + ".png"), out)

# para las piernas, rellenar por detrás (zona de la entrepierna) con tela
legs_rgb = cv2.inpaint(im, ((m < 0.5) & (yy > 880) & (yy < 1000) & (np.abs(xx - 515) < 40)).astype(np.uint8), 5,
                       cv2.INPAINT_TELEA)
save("leg_l", m * LEG_L, legs_rgb)
save("leg_r", m * LEG_R, legs_rgb)
save("arm_l_up", m * LAu)
save("arm_l_fore", m * LAf)
save("arm_r_up", m * RAu)
save("arm_r_fore", m * RAf)
save("torso", torso)

# vista de control con colores por pieza
cols = {"leg_l": (255, 80, 80), "leg_r": (80, 80, 255), "arm_l_up": (80, 255, 80), "arm_l_fore": (0, 160, 0),
        "arm_r_up": (255, 255, 0), "arm_r_fore": (0, 200, 255), "torso": (200, 120, 255)}
dbg = np.full_like(im, 40).astype(np.float32)
for k, c in cols.items():
    a = cv2.imread(os.path.join(OUT, k + ".png"), cv2.IMREAD_UNCHANGED)[..., 3:] / 255.0
    dbg = dbg * (1 - a * 0.6) + (im * 0.4 + np.array(c) * 0.6) * a * 0.6 / 0.6 * 0.6 + 0 * a
cv2.imwrite(os.path.join(HERE, "..", "..", "_dbg_parts.jpg") if False else "/tmp/claude-0/s/548243562747/scratchpad/rig/parts_dbg.jpg",
            cv2.resize(dbg.astype(np.uint8)[250:1536, 150:900], None, fx=0.6, fy=0.6))

# ---------------- portada: letrero sin texto (para efecto de escritura) ----
cv = cv2.imread(os.path.join(HERE, "..", "portada.png"))
hsv = cv2.cvtColor(cv, cv2.COLOR_BGR2HSV)
sat = hsv[..., 1].astype(np.float32)
val = hsv[..., 2].astype(np.float32)
lines = {"l1": (520, 690), "l2": (690, 932), "l3": (1005, 1165)}
txt = np.zeros((H, W), np.uint8)
for (y0, y1) in lines.values():
    zone = (yy >= y0) & (yy < y1) & (xx > 150) & (xx < 866)
    txt |= (zone & ((sat > 70) | (val < 150))).astype(np.uint8)
txt |= (((yy >= 895) & (yy < 948) & (xx > 395) & (xx < 478)) & ((sat > 70) | (val < 150))).astype(np.uint8)
txt = cv2.dilate(txt, np.ones((7, 7), np.uint8))
blank = cv2.inpaint(cv, txt * 255, 7, cv2.INPAINT_TELEA)
cv2.imwrite(os.path.join(OUT, "cover_blank.png"), blank)
cv2.imwrite(os.path.join(OUT, "cover_textmask.png"), txt * 255)
cv2.imwrite("/tmp/claude-0/s/548243562747/scratchpad/rig/cover_dbg.jpg",
            cv2.resize(np.hstack([cv, blank]), None, fx=0.4, fy=0.4))
print("ok")
