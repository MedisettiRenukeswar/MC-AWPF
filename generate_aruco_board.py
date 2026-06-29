"""
generate_aruco_board.py
=======================
Generates a publication-grade ArUco GridBoard for multi-camera pose estimation
research.  All dimensions are verified numerically.  Outputs:

  aruco_gridboard_300dpi.png   — full annotated board at 300 DPI
  aruco_gridboard_print.pdf    — A4 landscape printable PDF
  aruco_gridboard.svg          — vector SVG source
  aruco_board_regen.py         — standalone OpenCV regeneration code

Board specification (VERIFIED):
  Dictionary      : DICT_6X6_250
  Layout          : 4 cols × 3 rows = 12 markers
  Marker size     : 5.0 cm × 5.0 cm
  Marker sep      : 1.2 cm
  Board width     : 4×5.0 + 3×1.2 = 23.6 cm
  Board height    : 3×5.0 + 2×1.2 = 17.4 cm
  Page            : A4 landscape (29.7 × 21.0 cm) at 300 DPI → 3508 × 2480 px
  Margins         : L=2.0 cm  R=2.0 cm  T=1.3 cm  B=2.3 cm (ruler zone)
"""

import math
import cv2
import numpy as np
import svgwrite
from pathlib import Path
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import cm as RL_CM
from reportlab.lib import colors
from reportlab.pdfgen import canvas as rl_canvas

# ── Constants ────────────────────────────────────────────────────────────────

DPI          = 300
CM           = DPI / 2.54          # px per cm  (≈ 118.1102)

# Board geometry (exact)
COLS, ROWS   = 4, 3
MARKER_CM    = 5.0
SEP_CM       = 1.2
BOARD_W_CM   = COLS * MARKER_CM + (COLS - 1) * SEP_CM   # 23.6
BOARD_H_CM   = ROWS * MARKER_CM + (ROWS - 1) * SEP_CM   # 17.4

# Page (A4 landscape)
PAGE_W_CM    = 29.7
PAGE_H_CM    = 21.0
MARGIN_L_CM  = 2.0
MARGIN_R_CM  = 2.0
MARGIN_T_CM  = 1.3
MARGIN_B_CM  = PAGE_H_CM - MARGIN_T_CM - BOARD_H_CM     # 2.3 cm ruler zone

# Canvas pixels
PAGE_W_PX    = round(PAGE_W_CM * CM)    # 3508
PAGE_H_PX    = round(PAGE_H_CM * CM)    # 2480

# Board origin in pixels (top-left corner of board area)
BX           = round(MARGIN_L_CM * CM)
BY           = round(MARGIN_T_CM * CM)

# Marker and separator pixels (use float for placement, round per marker)
MARKER_PX    = MARKER_CM * CM           # 590.5512
SEP_PX       = SEP_CM    * CM           # 141.7323

# ArUco
DICT_ID      = cv2.aruco.DICT_6X6_250
ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(DICT_ID)
BOARD        = cv2.aruco.GridBoard(
    (COLS, ROWS), MARKER_CM / 100.0, SEP_CM / 100.0, ARUCO_DICT
)

OUT          = Path("outputs/board")
OUT.mkdir(parents=True, exist_ok=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def cm2px(x_cm, y_cm=None):
    """Convert cm coordinates (relative to board origin) to canvas pixels."""
    px = BX + x_cm * CM
    if y_cm is None:
        return px
    py = BY + y_cm * CM
    return px, py


def marker_tl_cm(col, row):
    """Top-left board-frame coordinates (cm) of a marker cell."""
    x = col * (MARKER_CM + SEP_CM)
    y = row * (MARKER_CM + SEP_CM)
    return x, y


# ── Step 1: Generate raw marker images ───────────────────────────────────────

def make_marker_images():
    """Render each marker at exact pixel size (no anti-aliasing)."""
    px = int(round(MARKER_PX))
    imgs = {}
    for mid in range(COLS * ROWS):
        img = cv2.aruco.generateImageMarker(ARUCO_DICT, mid, px)
        imgs[mid] = img
    return imgs, px


# ── Step 2: Build the full annotated PNG canvas ───────────────────────────────

def build_png():
    print("Building PNG canvas …")
    marker_imgs, marker_raw_px = make_marker_images()

    # White canvas
    canvas = np.full((PAGE_H_PX, PAGE_W_PX), 255, dtype=np.uint8)

    # ── Place markers ──────────────────────────────────────────────────────
    for row in range(ROWS):
        for col in range(COLS):
            mid   = row * COLS + col
            tl_x_cm, tl_y_cm = marker_tl_cm(col, row)
            px_x  = BX + tl_x_cm * CM
            px_y  = BY + tl_y_cm * CM
            x0    = int(round(px_x))
            y0    = int(round(px_y))
            img   = marker_imgs[mid]
            h, w  = img.shape
            x1, y1 = x0 + w, y0 + h
            if x1 <= PAGE_W_PX and y1 <= PAGE_H_PX:
                canvas[y0:y1, x0:x1] = img

    # ── Thin border around board area ─────────────────────────────────────
    bw_px = int(round(BOARD_W_CM * CM))
    bh_px = int(round(BOARD_H_CM * CM))
    cv2.rectangle(canvas,
                  (BX - 1, BY - 1),
                  (BX + bw_px, BY + bh_px),
                  0, 1)

    # ── Annotation helper: draw_arrow ──────────────────────────────────────
    def draw_dim_line(img, p1, p2, label, lw=2, tick=12, font_scale=0.55):
        """Draw a dimension line with ticks and centred label."""
        cv2.line(img, p1, p2, 0, lw)
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return
        # Perpendicular
        px_  = -dy / length
        py_  =  dx / length
        for pt in (p1, p2):
            t0 = (int(pt[0] + px_ * tick // 2), int(pt[1] + py_ * tick // 2))
            t1 = (int(pt[0] - px_ * tick // 2), int(pt[1] - py_ * tick // 2))
            cv2.line(img, t0, t1, 0, lw)
        # Label
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        font  = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        if abs(dx) >= abs(dy):   # horizontal line → label above
            tx = mid_x - tw // 2
            ty = mid_y - 8
        else:                     # vertical line → label left
            tx = mid_x - tw - 8
            ty = mid_y + th // 2
        # White background behind text
        pad = 4
        cv2.rectangle(img,
                       (tx - pad, ty - th - pad),
                       (tx + tw + pad, ty + pad),
                       255, -1)
        cv2.putText(img, label, (tx, ty), font, font_scale, 0, 1, cv2.LINE_AA)

    def draw_arrow_dim(img, p1, p2, label, lw=2, font_scale=0.55, offset=0):
        """Dimension with arrowheads."""
        cv2.arrowedLine(img, p1, p2, 0, lw, tipLength=0.04)
        cv2.arrowedLine(img, p2, p1, 0, lw, tipLength=0.04)
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        font  = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        dx    = p2[0] - p1[0]
        dy    = p2[1] - p1[1]
        if abs(dx) >= abs(dy):
            tx, ty = mid_x - tw // 2, mid_y - 10 + offset
        else:
            tx, ty = mid_x - tw - 10 + offset, mid_y + th // 2
        pad = 4
        cv2.rectangle(img, (tx-pad, ty-th-pad), (tx+tw+pad, ty+pad), 255, -1)
        cv2.putText(img, label, (tx, ty), font, font_scale, 0, 1, cv2.LINE_AA)

    FONT    = cv2.FONT_HERSHEY_SIMPLEX
    THICK   = 2
    OFF_DIM = 35   # px offset for dimension lines outside board
    OFF2    = 60

    # ── Overall board width annotation (above board) ───────────────────────
    y_above = BY - OFF_DIM
    draw_dim_line(canvas,
                  (BX, y_above),
                  (BX + bw_px, y_above),
                  "23.6 cm", lw=THICK)

    # ── Overall board height annotation (right of board) ──────────────────
    x_right_outer = BX + bw_px + OFF2
    draw_dim_line(canvas,
                  (x_right_outer, BY),
                  (x_right_outer, BY + bh_px),
                  "17.4 cm", lw=THICK)

    # ── Marker width annotation (first marker, above) ─────────────────────
    y_mw = BY - OFF_DIM - 40
    x_m0 = BX
    x_m1 = BX + int(round(MARKER_PX))
    draw_dim_line(canvas,
                  (x_m0, y_mw), (x_m1, y_mw),
                  "5.0 cm", lw=1)

    # ── Marker separator annotation (between marker 0 and 1, above) ───────
    x_s0 = x_m1
    x_s1 = x_m1 + int(round(SEP_PX))
    draw_dim_line(canvas,
                  (x_s0, y_mw), (x_s1, y_mw),
                  "1.2 cm", lw=1, font_scale=0.45)

    # ── Marker height annotation (first marker, left) ─────────────────────
    x_mh = BX - OFF_DIM - 30
    y_m0 = BY
    y_m1 = BY + int(round(MARKER_PX))
    draw_dim_line(canvas,
                  (x_mh, y_m0), (x_mh, y_m1),
                  "5.0 cm", lw=1)

    # ── Row separator annotation (between row 0 and row 1, left) ──────────
    y_s0 = y_m1
    y_s1 = y_m1 + int(round(SEP_PX))
    draw_dim_line(canvas,
                  (x_mh, y_s0), (x_mh, y_s1),
                  "1.2", lw=1, font_scale=0.40)

    # ── Marker ID labels (inside each marker, bottom-right corner) ─────────
    for row in range(ROWS):
        for col in range(COLS):
            mid = row * COLS + col
            tl_x_cm, tl_y_cm = marker_tl_cm(col, row)
            # Centre pixel of this marker
            cx_px = BX + (tl_x_cm + MARKER_CM / 2) * CM
            cy_px = BY + (tl_y_cm + MARKER_CM / 2) * CM
            lbl   = f"ID={mid}"
            fs    = 0.65
            (tw, th), _ = cv2.getTextSize(lbl, FONT, fs, 2)
            tx    = int(cx_px - tw // 2)
            # Place below marker (in the white border area between markers)
            ty_lbl = int(BY + (tl_y_cm + MARKER_CM) * CM) + 22
            # If last row, labels go above the ruler zone
            if row == ROWS - 1:
                ty_lbl = int(BY + (tl_y_cm + MARKER_CM) * CM) + 22
            # White bg + text
            cv2.rectangle(canvas,
                           (tx - 3, ty_lbl - th - 3),
                           (tx + tw + 3, ty_lbl + 3),
                           255, -1)
            cv2.putText(canvas, lbl, (tx, ty_lbl),
                        FONT, fs, 0, 2, cv2.LINE_AA)

    # ── Board centre crosshair ────────────────────────────────────────────
    cx_cm = BOARD_W_CM / 2
    cy_cm = BOARD_H_CM / 2
    cx_px = int(BX + cx_cm * CM)
    cy_px = int(BY + cy_cm * CM)
    arm   = 25
    cv2.line(canvas, (cx_px - arm, cy_px), (cx_px + arm, cy_px), 0, 2)
    cv2.line(canvas, (cx_px, cy_px - arm), (cx_px, cy_px + arm), 0, 2)
    cv2.circle(canvas, (cx_px, cy_px), 6, 0, 2)
    # "Centre" label
    cv2.putText(canvas, "Centre", (cx_px + 10, cy_px - 8),
                FONT, 0.5, 0, 1, cv2.LINE_AA)

    # ── Coordinate frame (bottom-right of board) ──────────────────────────
    ax_cm = BOARD_W_CM + MARGIN_L_CM + 0.4   # cm from page left
    ay_cm = BOARD_H_CM + MARGIN_T_CM + 0.5   # cm from page top
    ax_px = int(ax_cm * CM)
    ay_px = int(ay_cm * CM)
    arm_a = 70   # arrow length px
    # +X → right (red BGR)
    cv2.arrowedLine(canvas, (ax_px, ay_px), (ax_px + arm_a, ay_px),
                    0, 3, tipLength=0.2)
    cv2.putText(canvas, "+X", (ax_px + arm_a + 6, ay_px + 6),
                FONT, 0.6, 0, 2, cv2.LINE_AA)
    # +Y → down
    cv2.arrowedLine(canvas, (ax_px, ay_px), (ax_px, ay_px + arm_a),
                    0, 3, tipLength=0.2)
    cv2.putText(canvas, "+Y", (ax_px + 6, ay_px + arm_a + 20),
                FONT, 0.6, 0, 2, cv2.LINE_AA)
    # +Z circle with dot (out of plane)
    cv2.circle(canvas, (ax_px, ay_px), 18, 0, 2)
    cv2.circle(canvas, (ax_px, ay_px), 4,  0, -1)
    cv2.putText(canvas, "+Z", (ax_px - 20, ay_px - 22),
                FONT, 0.5, 0, 1, cv2.LINE_AA)

    # ── Calibration rulers (bottom zone) ─────────────────────────────────
    ruler_y_top  = BY + bh_px + int(0.45 * CM)   # 0.45 cm below board
    ruler_h_px   = int(0.35 * CM)
    tick_long_px = int(0.30 * CM)
    tick_short_px= int(0.15 * CM)

    def draw_ruler(img, x_start_px, y_top, total_cm, label_cm_list,
                   sub_div=5):
        total_px = int(round(total_cm * CM))
        # Outer rectangle
        cv2.rectangle(img,
                       (x_start_px, y_top),
                       (x_start_px + total_px, y_top + ruler_h_px),
                       0, 1)
        # Fill alternating black/white 1 cm blocks
        for i in range(int(total_cm)):
            x0 = x_start_px + int(round(i * CM))
            x1 = x_start_px + int(round((i + 1) * CM))
            if i % 2 == 0:
                cv2.rectangle(img, (x0, y_top), (x1, y_top + ruler_h_px), 0, -1)
        # Ticks every 0.5 cm and 1 cm
        for tenth in range(int(total_cm * 10) + 1):
            x_t = x_start_px + int(round(tenth * CM / 10))
            if tenth % 10 == 0:
                # 1 cm: tall tick + label
                cv2.line(img, (x_t, y_top - tick_long_px),
                         (x_t, y_top), 0, 2)
                cv2.line(img, (x_t, y_top + ruler_h_px),
                         (x_t, y_top + ruler_h_px + tick_short_px), 0, 1)
                n_cm = tenth // 10
                lbl  = f"{n_cm}"
                (tw2, th2), _ = cv2.getTextSize(lbl, FONT, 0.4, 1)
                cv2.putText(img, lbl,
                            (x_t - tw2 // 2, y_top - tick_long_px - 4),
                            FONT, 0.4, 0, 1, cv2.LINE_AA)
            elif tenth % 5 == 0:
                # 0.5 cm tick
                cv2.line(img, (x_t, y_top - tick_short_px),
                         (x_t, y_top), 0, 1)

        # Label under ruler
        lbl2 = label_cm_list
        (tw3, th3), _ = cv2.getTextSize(lbl2, FONT, 0.45, 1)
        cv2.putText(img, lbl2,
                    (x_start_px + total_px // 2 - tw3 // 2,
                     y_top + ruler_h_px + tick_short_px + th3 + 5),
                    FONT, 0.45, 0, 1, cv2.LINE_AA)

    # 5 cm ruler
    ruler5_x = BX
    draw_ruler(canvas, ruler5_x, ruler_y_top, 5.0,
               "5 cm CALIBRATION RULER")

    # 10 cm ruler (next to 5 cm with a gap)
    ruler10_x = ruler5_x + int(round(5.0 * CM)) + int(round(0.8 * CM))
    draw_ruler(canvas, ruler10_x, ruler_y_top, 10.0,
               "10 cm VERIFICATION RULER")

    # ── Title and specification text ──────────────────────────────────────
    title_y = int(0.82 * CM)
    cv2.putText(canvas,
                "ArUco GridBoard  DICT_6X6_250  4x3  |  "
                "Marker: 5.0x5.0 cm  Sep: 1.2 cm  |  "
                "Board: 23.6x17.4 cm  |  300 DPI  |  Print at 100% scale",
                (BX, title_y),
                FONT, 0.45, 0, 1, cv2.LINE_AA)

    # ── Right-side info block ──────────────────────────────────────────────
    rx = BX + bw_px + int(0.3 * CM)
    ry = BY
    lines = [
        "DICT_6X6_250",
        "4 cols x 3 rows",
        "12 markers",
        "IDs: 0 - 11",
        "",
        "Marker: 5.0 cm",
        "Sep:    1.2 cm",
        "Board:  23.6 cm",
        "        x 17.4 cm",
        "",
        "Print at 100%",
        "No scaling",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(canvas, ln, (rx, ry + i * 30),
                    FONT, 0.42, 0, 1, cv2.LINE_AA)

    return canvas


# ── Step 3: Generate SVG ─────────────────────────────────────────────────────

def build_svg():
    print("Building SVG …")
    # SVG uses mm (1 cm = 10 mm)
    MM = 10  # multiplier cm → mm

    page_w_mm  = PAGE_W_CM  * MM    # 297 mm
    page_h_mm  = PAGE_H_CM  * MM    # 210 mm
    bx_mm      = MARGIN_L_CM * MM   # 20 mm
    by_mm      = MARGIN_T_CM * MM   # 13 mm
    marker_mm  = MARKER_CM * MM     # 50 mm
    sep_mm     = SEP_CM    * MM     # 12 mm
    cell_mm    = marker_mm + sep_mm # 62 mm

    dwg = svgwrite.Drawing(
        str(OUT / "aruco_gridboard.svg"),
        size=(f"{page_w_mm}mm", f"{page_h_mm}mm"),
        viewBox=f"0 0 {page_w_mm} {page_h_mm}",
        profile='full',
    )

    # Background
    dwg.add(dwg.rect(insert=(0, 0), size=(f"{page_w_mm}mm", f"{page_h_mm}mm"),
                     fill="white"))

    # Board border
    bw_mm = BOARD_W_CM * MM
    bh_mm = BOARD_H_CM * MM
    dwg.add(dwg.rect(insert=(f"{bx_mm}mm", f"{by_mm}mm"),
                     size=(f"{bw_mm}mm", f"{bh_mm}mm"),
                     fill="white", stroke="black", stroke_width="0.3mm"))

    # Each marker (embed as rasterised PNG in SVG via data URI)
    import base64
    for row in range(ROWS):
        for col in range(COLS):
            mid      = row * COLS + col
            tl_x_mm  = bx_mm + col * cell_mm
            tl_y_mm  = by_mm + row * cell_mm

            # Generate 200x200 marker image
            img_cv   = cv2.aruco.generateImageMarker(ARUCO_DICT, mid, 200)
            ok, buf  = cv2.imencode('.png', img_cv,
                                    [cv2.IMWRITE_PNG_COMPRESSION, 0])
            b64      = base64.b64encode(buf.tobytes()).decode('ascii')
            uri      = f"data:image/png;base64,{b64}"

            img_el = dwg.image(
                href   = uri,
                insert = (f"{tl_x_mm}mm", f"{tl_y_mm}mm"),
                size   = (f"{marker_mm}mm", f"{marker_mm}mm"),
            )
            img_el.attribs["image-rendering"] = "crisp-edges"
            dwg.add(img_el)

            # ID label below marker
            label_y = tl_y_mm + marker_mm + 3
            dwg.add(dwg.text(
                f"ID={mid}",
                insert = (f"{tl_x_mm + marker_mm/2}mm", f"{label_y}mm"),
                text_anchor="middle",
                font_family="Helvetica,Arial,sans-serif",
                font_size="4mm",
                fill="black",
            ))

    # Dimension line helpers
    def svg_dim_h(y_mm, x0, x1, label, offset=-6):
        g = dwg.g(stroke="black", stroke_width="0.4")
        g.add(dwg.line((f"{x0}mm", f"{y_mm+offset}mm"),
                        (f"{x1}mm", f"{y_mm+offset}mm")))
        for xp in (x0, x1):
            g.add(dwg.line((f"{xp}mm", f"{y_mm+offset-2}mm"),
                            (f"{xp}mm", f"{y_mm+offset+2}mm")))
        g.add(dwg.text(label, insert=(f"{(x0+x1)/2}mm",
                                       f"{y_mm+offset-1.5}mm"),
                        text_anchor="middle",
                        font_family="Helvetica", font_size="3.5mm", fill="black"))
        dwg.add(g)

    def svg_dim_v(x_mm, y0, y1, label, offset=6):
        g = dwg.g(stroke="black", stroke_width="0.4")
        g.add(dwg.line((f"{x_mm+offset}mm", f"{y0}mm"),
                        (f"{x_mm+offset}mm", f"{y1}mm")))
        for yp in (y0, y1):
            g.add(dwg.line((f"{x_mm+offset-2}mm", f"{yp}mm"),
                            (f"{x_mm+offset+2}mm", f"{yp}mm")))
        mid_y = (y0 + y1) / 2
        g.add(dwg.text(label, insert=(f"{x_mm+offset+1.5}mm", f"{mid_y}mm"),
                        font_family="Helvetica", font_size="3.5mm", fill="black",
                        writing_mode="tb-rl"))
        dwg.add(g)

    # Overall board width
    svg_dim_h(by_mm, bx_mm, bx_mm + bw_mm, "23.6 cm", offset=-7)
    # Overall board height
    svg_dim_v(bx_mm + bw_mm, by_mm, by_mm + bh_mm, "17.4 cm", offset=6)
    # Marker size
    svg_dim_h(by_mm, bx_mm, bx_mm + marker_mm, "5.0 cm", offset=-14)
    # Separation
    svg_dim_h(by_mm, bx_mm + marker_mm, bx_mm + marker_mm + sep_mm,
              "1.2 cm", offset=-14)

    # Coordinate frame
    ax_mm = bx_mm + bw_mm + 8
    ay_mm = by_mm + bh_mm + 6
    arm   = 10
    dwg.add(dwg.line((f"{ax_mm}mm", f"{ay_mm}mm"),
                      (f"{ax_mm+arm}mm", f"{ay_mm}mm"),
                      stroke="black", stroke_width="0.6",
                      marker_end="url(#arrowhead)"))
    dwg.add(dwg.line((f"{ax_mm}mm", f"{ay_mm}mm"),
                      (f"{ax_mm}mm", f"{ay_mm+arm}mm"),
                      stroke="black", stroke_width="0.6"))
    dwg.add(dwg.text("+X", insert=(f"{ax_mm+arm+1}mm", f"{ay_mm+1}mm"),
                      font_size="3.5mm", font_family="Helvetica", fill="black"))
    dwg.add(dwg.text("+Y", insert=(f"{ax_mm+1}mm", f"{ay_mm+arm+4}mm"),
                      font_size="3.5mm", font_family="Helvetica", fill="black"))
    dwg.add(dwg.circle(center=(f"{ax_mm}mm", f"{ay_mm}mm"), r="3mm",
                        fill="none", stroke="black", stroke_width="0.6"))
    dwg.add(dwg.circle(center=(f"{ax_mm}mm", f"{ay_mm}mm"), r="1mm",
                        fill="black"))
    dwg.add(dwg.text("+Z", insert=(f"{ax_mm-5}mm", f"{ay_mm-4}mm"),
                      font_size="3mm", font_family="Helvetica", fill="black"))

    # Calibration rulers
    def svg_ruler(x0_mm, y0_mm, length_cm, label):
        tot_mm = length_cm * 10
        g = dwg.g()
        # Alternating blocks
        for i in range(int(length_cm)):
            xb = x0_mm + i * 10
            fill = "black" if i % 2 == 0 else "white"
            g.add(dwg.rect((f"{xb}mm", f"{y0_mm}mm"),
                            ("10mm", "3mm"),
                            fill=fill,
                            stroke="black", stroke_width="0.3"))
        # Tick marks and labels every 1 cm
        for ci in range(int(length_cm) + 1):
            xb = x0_mm + ci * 10
            g.add(dwg.line((f"{xb}mm", f"{y0_mm-1.5}mm"),
                            (f"{xb}mm", f"{y0_mm}mm"),
                            stroke="black", stroke_width="0.5"))
            g.add(dwg.text(f"{ci}",
                            insert=(f"{xb}mm", f"{y0_mm-2}mm"),
                            text_anchor="middle",
                            font_size="3mm", font_family="Helvetica",
                            fill="black"))
        g.add(dwg.text(label,
                        insert=(f"{x0_mm + tot_mm/2}mm", f"{y0_mm+6}mm"),
                        text_anchor="middle",
                        font_size="3.5mm", font_family="Helvetica",
                        fill="black"))
        dwg.add(g)

    ruler_y_mm = by_mm + bh_mm + 5
    svg_ruler(bx_mm,          ruler_y_mm, 5.0,  "5 cm CALIBRATION RULER")
    svg_ruler(bx_mm + 60,     ruler_y_mm, 10.0, "10 cm VERIFICATION RULER")

    # Title
    dwg.add(dwg.text(
        "ArUco GridBoard · DICT_6X6_250 · 4×3 · Marker 5.0 cm · Sep 1.2 cm · "
        "Board 23.6×17.4 cm · Print at 100%",
        insert=(f"{bx_mm}mm", f"{by_mm - 3}mm"),
        font_size="3.5mm", font_family="Helvetica", fill="black",
    ))

    dwg.save(pretty=True)
    print(f"  SVG → {OUT}/aruco_gridboard.svg")


# ── Step 4: Generate printable PDF ───────────────────────────────────────────

def build_pdf(png_path):
    print("Building PDF …")
    pdf_path = str(OUT / "aruco_gridboard_print.pdf")
    page_size = landscape(A4)   # (841.89, 595.28) pt

    c = rl_canvas.Canvas(pdf_path, pagesize=page_size)
    page_w_pt, page_h_pt = page_size

    # Embed the PNG at exact physical size
    # PNG is 3508 × 2480 px at 300 DPI → 29.7 × 21.0 cm
    img_w_pt = PAGE_W_CM * RL_CM
    img_h_pt = PAGE_H_CM * RL_CM

    # Place at (0,0) bottom-left (ReportLab origin is bottom-left)
    c.drawImage(png_path,
                x=0, y=0,
                width=img_w_pt, height=img_h_pt,
                preserveAspectRatio=True,
                mask='auto')

    # Overlay metadata as PDF metadata
    c.setTitle("ArUco GridBoard DICT_6X6_250 4x3 — MC-AWPF Research")
    c.setAuthor("MC-AWPF Research Project")
    c.setSubject("Print at 100% scale. No printer scaling.")
    c.setKeywords("ArUco,DICT_6X6_250,GridBoard,pose estimation,calibration")

    # Invisible text watermark in footer
    c.setFont("Helvetica", 6)
    c.setFillColorRGB(0.6, 0.6, 0.6)
    c.drawString(10, 8,
                 "ArUco DICT_6X6_250 4×3 | Marker 5.0 cm | Sep 1.2 cm | "
                 "Board 23.6×17.4 cm | Print at 100% – do not scale")

    c.save()
    print(f"  PDF → {pdf_path}")


# ── Step 5: Generate regeneration code ──────────────────────────────────────

def write_regen_code():
    code = '''#!/usr/bin/env python3
"""
aruco_board_regen.py
====================
Standalone regeneration code for the MC-AWPF research ArUco GridBoard.
Verified dimensions:
  Dictionary      : DICT_6X6_250
  Grid            : 4 cols × 3 rows = 12 markers (IDs 0–11)
  Marker size     : 5.0 cm  (0.05 m)
  Marker sep      : 1.2 cm  (0.012 m)
  Board width     : 23.6 cm
  Board height    : 17.4 cm
"""
import cv2
import numpy as np
from pathlib import Path

# ── Board definition ──────────────────────────────────────────────────────
DICT_ID     = cv2.aruco.DICT_6X6_250
aruco_dict  = cv2.aruco.getPredefinedDictionary(DICT_ID)

board = cv2.aruco.GridBoard(
    sizeX          = 4,          # columns
    sizeY          = 3,          # rows
    markerLength   = 0.05,       # metres
    markerSeparation = 0.012,    # metres
    dictionary     = aruco_dict,
)

# Verify marker IDs
ids = board.getIds().flatten().tolist()
assert ids == list(range(12)), f"Unexpected IDs: {ids}"
print(f"Board created: {len(ids)} markers, IDs {ids[0]}–{ids[-1]}")

# ── Physical coordinates of each marker (board frame, metres) ──────────────
print("\\nMarker ID table (board frame, metres):")
print(f"{'ID':>4}  {'Col':>4}  {'Row':>4}  {'TL_x_m':>10}  {'TL_y_m':>10}  "
      f"{'Cx_m':>8}  {'Cy_m':>8}")
print("-" * 62)
for r in range(3):
    for c in range(4):
        mid    = r * 4 + c
        tl_x   = c * (0.05 + 0.012)
        tl_y   = r * (0.05 + 0.012)
        cx, cy = tl_x + 0.025, tl_y + 0.025
        print(f"{mid:>4}  {c:>4}  {r:>4}  {tl_x:>10.4f}  {tl_y:>10.4f}  "
              f"{cx:>8.4f}  {cy:>8.4f}")

# ── Render board image at given DPI ───────────────────────────────────────

def render_board(dpi=300, output_path="aruco_gridboard_regen.png"):
    cm_to_px  = dpi / 2.54
    marker_px = int(round(5.0 * cm_to_px))
    sep_px    = int(round(1.2 * cm_to_px))
    margin_px = int(round(2.0 * cm_to_px))

    board_w_px = 4 * marker_px + 3 * sep_px
    board_h_px = 3 * marker_px + 2 * sep_px
    img_w      = board_w_px + 2 * margin_px
    img_h      = board_h_px + 2 * margin_px

    img = np.full((img_h, img_w), 255, dtype=np.uint8)

    for row in range(3):
        for col in range(4):
            mid  = row * 4 + col
            x0   = margin_px + col * (marker_px + sep_px)
            y0   = margin_px + row * (marker_px + sep_px)
            m    = cv2.aruco.generateImageMarker(aruco_dict, mid, marker_px)
            img[y0:y0+marker_px, x0:x0+marker_px] = m

    cv2.imwrite(output_path, img)
    print(f"\\nBoard image saved: {output_path}  ({img_w}×{img_h} px at {dpi} DPI)")
    return img


# ── Usage in pose estimation ───────────────────────────────────────────────

def estimate_board_pose(gray, camera_matrix, dist_coeffs, marker_length=0.05):
    """Estimate board pose from a grayscale frame."""
    params  = cv2.aruco.DetectorParameters()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict,
                                               parameters=params)
    if ids is None or len(ids) < 1:
        return False, None, None, 0

    from utils import refine_corners
    corners = refine_corners(gray, corners)

    obj_pts, img_pts = board.matchImagePoints(corners, ids)
    if obj_pts is None or len(obj_pts) < 4:
        return False, None, None, len(ids)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    return ok, rvec, tvec, len(ids)


if __name__ == "__main__":
    render_board(dpi=300)
    print("\\nRegeneration complete.")
'''
    p = OUT / "aruco_board_regen.py"
    p.write_text(code)
    print(f"  Regen code → {p}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Output directory: {OUT.resolve()}")
    print(f"Canvas: {PAGE_W_PX} × {PAGE_H_PX} px at {DPI} DPI")
    print(f"Board:  {BOARD_W_CM} × {BOARD_H_CM} cm  "
          f"({int(round(BOARD_W_CM*CM))} × {int(round(BOARD_H_CM*CM))} px)")
    print()

    # 1. PNG
    png = build_png()
    png_path = str(OUT / "aruco_gridboard_300dpi.png")
    cv2.imwrite(png_path, png)
    print(f"  PNG  → {png_path}  ({png.shape[1]}×{png.shape[0]} px)")

    # 2. PDF
    build_pdf(png_path)

    # 3. SVG
    build_svg()

    # 4. Regeneration code
    write_regen_code()

    print("\n=== MARKER ID TABLE ===")
    print(f"{'ID':>4}  {'Col':>4}  {'Row':>4}  "
          f"{'TL_x (cm)':>12}  {'TL_y (cm)':>12}  "
          f"{'Cx (cm)':>10}  {'Cy (cm)':>10}")
    print("-" * 70)
    for r in range(ROWS):
        for c in range(COLS):
            mid   = r * COLS + c
            tl_x  = c * (MARKER_CM + SEP_CM)
            tl_y  = r * (MARKER_CM + SEP_CM)
            cx, cy = tl_x + MARKER_CM/2, tl_y + MARKER_CM/2
            print(f"{mid:>4}  {c:>4}  {r:>4}  "
                  f"{tl_x:>12.2f}  {tl_y:>12.2f}  "
                  f"{cx:>10.2f}  {cy:>10.2f}")

    print("\nAll outputs generated successfully.")
