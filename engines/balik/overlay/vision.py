import os
import json
import ctypes
import threading
import numpy as np
import cv2
import mss

from engines.balik.shapes import ALL_SHAPES_DEFS, BOARD_ROWS, BOARD_COLS

OVERLAY_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(OVERLAY_DIR, "calibration.json")
TEMPLATES_DIR = os.path.join(OVERLAY_DIR, "templates")

# Geometric grid specs only (no fake Tailwind Hue priors!)
SHAPE_GEOM_SPECS = [
    {"id": 0, "rows": 1, "cols": 1},  # 1x1
    {"id": 1, "rows": 2, "cols": 2},  # 2x2
    {"id": 2, "rows": 3, "cols": 1},  # 1x3
    {"id": 3, "rows": 2, "cols": 2},  # L
    {"id": 4, "rows": 2, "cols": 2},  # Ters-L
    {"id": 5, "rows": 2, "cols": 3},  # Z
    {"id": 6, "rows": 2, "cols": 3},  # Deluxe 2x3
]


def enable_windows_dpi_awareness():
    """Prevent coordinate drift on Windows 125%/150% DPI scaling."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class PassiveScreenReader:
    """
    v3 100% read-only passive screen reader:
      - Thread-local persistent mss.mss() (zero per-frame handle churn, thread-safe on Windows)
      - Per-cell 24x CIELAB Delta-E baseline for board occupancy
      - Empty preview box CIELAB background baseline (shape_bg_lab) -> Delta-E > 20.0 foreground mask
      - Primary real-sprite cv2.matchTemplate(TM_CCOEFF_NORMED) if templates/0..6.png exist
      - Fallback: Delta-E silhouette + board_rect cell scale (cleanly separates 1x1 vs 2x2, no fake Hue)
    """
    def __init__(self):
        enable_windows_dpi_awareness()
        self._tls = threading.local()
        self.board_rect = None
        self.shape_rect = None
        self.cell_lab_baselines = None  # (24, 3)
        self.shape_bg_lab = None        # (3,) mean LAB of empty preview box
        self.sprite_templates = self._load_sprite_templates()
        self.load_calibration()

        self.shape_templates = []
        for s_def in ALL_SHAPES_DEFS:
            max_r = max(r for r, _ in s_def) + 1
            max_c = max(c for _, c in s_def) + 1
            mat = np.zeros((max_r, max_c), dtype=np.float32)
            for r, c in s_def:
                mat[r, c] = 1.0
            self.shape_templates.append(mat)

    def _get_sct(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._tls.sct = sct
        return sct

    def _load_sprite_templates(self):
        loaded = {}
        if not os.path.isdir(TEMPLATES_DIR):
            return loaded
        for s_id in range(len(SHAPE_GEOM_SPECS)):
            p = os.path.join(TEMPLATES_DIR, f"{s_id}.png")
            if os.path.exists(p):
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                if img is not None:
                    loaded[s_id] = img
        return loaded if len(loaded) == len(SHAPE_GEOM_SPECS) else {}

    def load_calibration(self):
        if os.path.exists(CALIB_PATH):
            try:
                with open(CALIB_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.board_rect = tuple(data["board_rect"])
                self.shape_rect = tuple(data["shape_rect"])
                self.cell_lab_baselines = data.get("cell_lab_baselines")
                self.shape_bg_lab = data.get("shape_bg_lab")
                return True
            except Exception:
                return False
        return False

    def save_calibration(self, board_rect, shape_rect, cell_lab_baselines=None, shape_bg_lab=None):
        self.board_rect = tuple(int(v) for v in board_rect)
        self.shape_rect = tuple(int(v) for v in shape_rect)
        self.cell_lab_baselines = cell_lab_baselines
        self.shape_bg_lab = shape_bg_lab
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "board_rect": list(self.board_rect),
                "shape_rect": list(self.shape_rect),
                "cell_lab_baselines": self.cell_lab_baselines,
                "shape_bg_lab": self.shape_bg_lab,
            }, f, indent=2)

    def grab_region(self, rect):
        x, y, w, h = rect
        mon = {"left": int(x), "top": int(y), "width": max(1, int(w)), "height": max(1, int(h))}
        raw = np.array(self._get_sct().grab(mon))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    def _extract_cell_lab_means(self, img_bgr):
        h, w = img_bgr.shape[:2]
        cell_h = h / BOARD_ROWS
        cell_w = w / BOARD_COLS
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        means = []
        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                y1 = int((r + 0.25) * cell_h)
                y2 = max(y1 + 1, int((r + 0.75) * cell_h))
                x1 = int((c + 0.25) * cell_w)
                x2 = max(x1 + 1, int((c + 0.75) * cell_w))
                means.append(lab[y1:y2, x1:x2].mean(axis=(0, 1)))
        return np.array(means, dtype=np.float32)

    def capture_empty_baseline(self):
        """Capture both 24-cell empty board LAB baseline AND empty preview box LAB background."""
        if not self.board_rect:
            return None
        img = self.grab_region(self.board_rect)
        means = self._extract_cell_lab_means(img)
        baseline = [[round(float(v), 2) for v in row] for row in means]

        shape_bg = self.shape_bg_lab
        if self.shape_rect:
            s_img = self.grab_region(self.shape_rect)
            s_lab = cv2.cvtColor(s_img, cv2.COLOR_BGR2LAB).astype(np.float32)
            shape_bg = [round(float(v), 2) for v in s_lab.mean(axis=(0, 1))]

        self.save_calibration(self.board_rect, self.shape_rect, baseline, shape_bg)
        return baseline

    def read_board_bitmask(self):
        if not self.board_rect:
            return 0
        img = self.grab_region(self.board_rect)
        bitmask = 0
        if self.cell_lab_baselines is not None and len(self.cell_lab_baselines) == 24:
            means = self._extract_cell_lab_means(img)
            base = np.array(self.cell_lab_baselines, dtype=np.float32)
            delta_e = np.linalg.norm(means - base, axis=1)
            for i in range(24):
                if delta_e[i] > 18.0:
                    bitmask |= (1 << i)
        else:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            h, w = img.shape[:2]
            cell_h, cell_w = h / BOARD_ROWS, w / BOARD_COLS
            for r in range(BOARD_ROWS):
                for c in range(BOARD_COLS):
                    y1, y2 = int((r + 0.25) * cell_h), max(1, int((r + 0.75) * cell_h))
                    x1, x2 = int((c + 0.25) * cell_w), max(1, int((c + 0.75) * cell_w))
                    m_hsv = hsv[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)].mean(axis=(0, 1))
                    if m_hsv[1] > 45.0:
                        bitmask |= (1 << (r * BOARD_COLS + c))
        return bitmask

    def read_incoming_shape(self):
        """
        Classify incoming shape (0..6) or return None if empty.
        1) If real game sprites exist in overlay/templates/{0..6}.png -> cv2.matchTemplate.
        2) Fallback: CIELAB Delta-E > 20.0 foreground mask + silhouette IoU + board cell scale.
        """
        if not self.shape_rect:
            return None
        img = self.grab_region(self.shape_rect)

        # Primary: real game sprite template matching
        if self.sprite_templates:
            best_id, best_val = None, 0.65
            ih, iw = img.shape[:2]
            for s_id, tmpl in self.sprite_templates.items():
                th, tw = tmpl.shape[:2]
                if th <= ih and tw <= iw:
                    res = cv2.matchTemplate(img, tmpl, cv2.TM_CCOEFF_NORMED)
                    _, max_v, _, _ = cv2.minMaxLoc(res)
                    if max_v > best_val:
                        best_val, best_id = max_v, s_id
            return best_id

        # Fallback: Delta-E background subtraction (or saturation fallback if uncalibrated)
        if self.shape_bg_lab is not None:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            bg = np.array(self.shape_bg_lab, dtype=np.float32).reshape(1, 1, 3)
            delta_e = np.linalg.norm(lab - bg, axis=2)
            fg = delta_e > 20.0
        else:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            fg = (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 60)

        fg_u8 = fg.astype(np.uint8) * 255
        coords = cv2.findNonZero(fg_u8)
        if coords is None or len(coords) < 20:
            return None

        x, y, w, h = cv2.boundingRect(coords)
        crop = fg_u8[y:y + h, x:x + w].astype(np.float32) / 255.0
        aspect = w / max(1.0, float(h))

        est_cols = est_rows = None
        if self.board_rect:
            cell_w = self.board_rect[2] / float(BOARD_COLS)
            cell_h = self.board_rect[3] / float(BOARD_ROWS)
            if cell_w > 4 and cell_h > 4:
                est_cols = w / cell_w
                est_rows = h / cell_h

        best_id, best_score = None, -1e9
        for spec, tmpl in zip(SHAPE_GEOM_SPECS, self.shape_templates):
            s_id = spec["id"]
            th, tw = spec["rows"], spec["cols"]
            t_aspect = tw / float(th)
            aspect_err = abs(np.log(max(0.1, aspect) / t_aspect))
            if aspect_err > 0.55:
                continue

            resized = cv2.resize(crop, (tw * 8, th * 8), interpolation=cv2.INTER_AREA)
            tmpl_up = cv2.resize(tmpl, (tw * 8, th * 8), interpolation=cv2.INTER_NEAREST)
            iou = float(np.minimum(resized, tmpl_up).sum() / (np.maximum(resized, tmpl_up).sum() + 1e-6))

            scale_pen = 0.0
            if est_cols is not None and est_rows is not None:
                scale_pen = 0.45 * (abs(est_cols - tw) + abs(est_rows - th))

            score = iou - 0.15 * aspect_err - scale_pen
            if score > best_score:
                best_score, best_id = score, s_id

        return best_id if best_score > 0.35 else None
