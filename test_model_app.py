"""
Football Detection Viewer — PySide6 App
========================================
Load a photo or video and run YOLOv8 inference with the trained best.pt model.
Displays bounding boxes with class-specific colours and labels.
Includes K-means jersey colour clustering for team detection.

Classes:
  0 → Ball        (orange)
  1 → Goalkeeper  (magenta / team-coloured)
  2 → Player      (cyan / team-coloured)
  3 → Referee     (yellow)

Usage:
    python test_model_app.py
    python test_model_app.py --weights path/to/best.pt
    python test_model_app.py --weights best.pt --conf 0.35
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QImage, QPixmap, QColor, QPainter, QDragEnterEvent, QDropEvent,
    QPalette, QPen, QBrush,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QFileDialog, QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy,
    QGroupBox, QCheckBox,
)

from ultralytics import YOLO

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT_DIR / "best.pt"

CLASS_NAMES = {0: "Ball", 1: "Goalkeeper", 2: "Player", 3: "Referee"}

# Default colours (used when team detection is off)
CLASS_COLORS_BGR = {
    0: (0, 140, 255),    # ball       → orange
    1: (255, 0, 200),    # goalkeeper → magenta
    2: (255, 220, 0),    # player     → cyan
    3: (0, 255, 255),    # referee    → yellow
}
CLASS_COLORS_HEX = {
    0: "#FF8C00",  # ball
    1: "#C800FF",  # goalkeeper
    2: "#00DCFF",  # player
    3: "#FFFF00",  # referee
}

# Team colours (BGR) — two distinct palettes for the two detected teams
TEAM_COLORS_BGR = {
    0: (255, 100, 50),    # Team A  → coral / red-ish
    1: (50, 220, 50),     # Team B  → green
}
TEAM_COLORS_HEX = {
    0: "#3264FF",  # Team A  (note: BGR → RGB flip → display)
    1: "#32DC32",  # Team B
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}


# ──────────────────────────────────────────────
# Jersey / Team Classifier  (K-Means)
# ──────────────────────────────────────────────
class JerseyClassifier:
    """
    Extracts dominant jersey colours from player crops using K-Means
    and assigns each player / goalkeeper to one of two teams.

    Pipeline per frame:
      1. For each player / GK detection → crop the upper-body (jersey) region.
      2. K-Means (k=4) on the crop pixels → pick the largest non-skin,
         non-green cluster as the "jersey colour".
      3. Collect all jersey colours in the frame.
      4. K-Means (k=2) on the jersey colours → two team centroids.
      5. Assign each detection to the nearest team centroid.
    """

    # Approximate green-pitch and skin tone ranges (HSV)
    PITCH_GREEN_LO = np.array([30, 40, 40])
    PITCH_GREEN_HI = np.array([85, 255, 255])
    SKIN_LO = np.array([0, 20, 70])
    SKIN_HI = np.array([25, 180, 255])

    def __init__(self):
        self.team_centroids = None   # (2, 3) array in RGB after first frame

    # ── public API ──────────────────────────
    def classify_frame(self, frame, detections):
        """
        Parameters
        ----------
        frame : np.ndarray  (BGR, HxWx3)
        detections : list of dict
            Each dict has keys: cls_id, conf, x1, y1, x2, y2

        Returns
        -------
        list of dict  — same detections with an added 'team' key (0 or 1),
                         and 'jersey_rgb' key.
        """
        jersey_colors = []
        person_indices = []  # indices into `detections` that are player/GK

        for i, det in enumerate(detections):
            if det["cls_id"] not in (1, 2):  # only players & goalkeepers
                det["team"] = -1
                det["jersey_rgb"] = None
                continue

            crop = self._get_jersey_crop(frame, det)
            if crop is None or crop.size == 0:
                det["team"] = -1
                det["jersey_rgb"] = None
                continue

            dominant = self._dominant_color(crop)
            if dominant is None:
                det["team"] = -1
                det["jersey_rgb"] = None
                continue

            det["jersey_rgb"] = dominant  # (R, G, B) 0-255
            jersey_colors.append(dominant)
            person_indices.append(i)

        # Need at least 2 distinct jersey colours to cluster into 2 teams
        if len(jersey_colors) < 2:
            for i in person_indices:
                detections[i]["team"] = 0
            return detections

        jersey_arr = np.array(jersey_colors, dtype=np.float32)

        # Cluster jersey colours into 2 teams
        try:
            km = KMeans(n_clusters=2, n_init=10, random_state=42)
            labels = km.fit_predict(jersey_arr)
            self.team_centroids = km.cluster_centers_  # (2, 3) RGB
        except Exception:
            for i in person_indices:
                detections[i]["team"] = 0
            return detections

        for idx, pi in enumerate(person_indices):
            detections[pi]["team"] = int(labels[idx])

        return detections

    def get_team_display_colors(self):
        """
        Return the actual detected team centroid colors as hex strings
        (for the UI swatches).
        """
        if self.team_centroids is None:
            return None, None
        c0 = self.team_centroids[0].astype(int).clip(0, 255)
        c1 = self.team_centroids[1].astype(int).clip(0, 255)
        hex0 = f"#{c0[0]:02x}{c0[1]:02x}{c0[2]:02x}"
        hex1 = f"#{c1[0]:02x}{c1[1]:02x}{c1[2]:02x}"
        return hex0, hex1

    # ── internals ───────────────────────────
    def _get_jersey_crop(self, frame, det):
        """Crop the upper-body / jersey region from the bounding box."""
        h_frame, w_frame = frame.shape[:2]
        x1 = max(int(det["x1"]), 0)
        y1 = max(int(det["y1"]), 0)
        x2 = min(int(det["x2"]), w_frame)
        y2 = min(int(det["y2"]), h_frame)

        box_h = y2 - y1
        box_w = x2 - x1
        if box_h < 10 or box_w < 10:
            return None

        # Take the middle vertical strip (avoid arms) and upper ~50 % (jersey)
        margin_x = int(box_w * 0.15)
        jersey_top = y1 + int(box_h * 0.15)
        jersey_bot = y1 + int(box_h * 0.55)
        crop = frame[jersey_top:jersey_bot, x1 + margin_x:x2 - margin_x]
        return crop

    def _dominant_color(self, crop, k=4):
        """
        Run K-Means on the crop pixels (in RGB) and return the dominant
        non-pitch, non-skin cluster centroid.
        """
        if crop is None or crop.size == 0:
            return None

        # Convert to RGB and HSV
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Mask out pitch-green & skin pixels
        mask_green = cv2.inRange(hsv, self.PITCH_GREEN_LO, self.PITCH_GREEN_HI)
        mask_skin = cv2.inRange(hsv, self.SKIN_LO, self.SKIN_HI)
        mask_exclude = mask_green | mask_skin
        mask_keep = ~mask_exclude.astype(bool)

        pixels = rgb.reshape(-1, 3)
        mask_flat = mask_keep.reshape(-1)
        filtered = pixels[mask_flat]

        if len(filtered) < k:
            # Fallback: use all pixels
            filtered = pixels
            if len(filtered) < k:
                return tuple(filtered.mean(axis=0).astype(int)) if len(filtered) > 0 else None

        try:
            km = KMeans(n_clusters=k, n_init=4, random_state=0, max_iter=50)
            km.fit(filtered.astype(np.float32))
        except Exception:
            return None

        # Pick the cluster with the most members
        labels_arr, counts = np.unique(km.labels_, return_counts=True)
        order = np.argsort(-counts)  # descending by count

        for idx in order:
            center = km.cluster_centers_[labels_arr[idx]].astype(int)
            # Make sure it isn't too dark (shadow) or too bright (white line)
            brightness = center.mean()
            if 35 < brightness < 240:
                return tuple(center.tolist())

        # Fallback: return the largest cluster regardless
        center = km.cluster_centers_[labels_arr[order[0]]].astype(int)
        return tuple(center.tolist())


# ──────────────────────────────────────────────
# Drawing
# ──────────────────────────────────────────────
def draw_detections(frame, results, conf_thresh=0.25, show_labels=True,
                    show_conf=True, team_mode=False, jersey_clf=None):
    """
    Draw bounding boxes on the frame.  When `team_mode` is True and
    `jersey_clf` is provided, players/GKs are coloured by team.

    Returns
    -------
    annotated : np.ndarray
    counts    : dict   {cls_id: int}
    team_counts : dict {0: int, 1: int}
    """
    counts = {cid: 0 for cid in CLASS_NAMES}
    team_counts = {0: 0, 1: 0}
    annotated = frame.copy()

    # Gather detections
    raw_dets = []
    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_thresh:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            raw_dets.append({
                "cls_id": cls_id, "conf": conf,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

    # Team classification
    if team_mode and jersey_clf is not None:
        raw_dets = jersey_clf.classify_frame(frame, raw_dets)

    # Draw
    for det in raw_dets:
        cls_id = det["cls_id"]
        conf = det["conf"]
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        counts[cls_id] = counts.get(cls_id, 0) + 1

        # Determine colour
        team = det.get("team", -1)
        if team_mode and team >= 0:
            color = TEAM_COLORS_BGR.get(team, (200, 200, 200))
            team_counts[team] = team_counts.get(team, 0) + 1
        else:
            color = CLASS_COLORS_BGR.get(cls_id, (200, 200, 200))

        # Thicker box for teams
        thickness = 3 if (team_mode and team >= 0) else 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness,
                      lineType=cv2.LINE_AA)

        # Small team-colour dot in the corner for quick identification
        if team_mode and team >= 0:
            cx, cy = x1 + 8, y1 + 8
            cv2.circle(annotated, (cx, cy), 5, color, -1, cv2.LINE_AA)

        # Label
        if show_labels:
            name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
            if team_mode and team >= 0:
                team_label = f"T{team + 1}"
                name = f"{name} [{team_label}]"
            label = f"{name} {conf:.0%}" if show_conf else name
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1
            )
            cv2.rectangle(
                annotated, (x1, y1 - th - 10), (x1 + tw + 8, y1),
                color, -1, lineType=cv2.LINE_AA,
            )
            cv2.putText(
                annotated, label, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                (0, 0, 0), 1, cv2.LINE_AA,
            )

    return annotated, counts, team_counts


def cv2_to_qpixmap(cv_img):
    """Convert an OpenCV BGR image to a QPixmap."""
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bpl = ch * w
    qimg = QImage(rgb.data, w, h, bpl, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


# ──────────────────────────────────────────────
# Stylesheet
# ──────────────────────────────────────────────
STYLESHEET = """
QMainWindow {
    background-color: #0d1117;
}

QLabel#title {
    color: #e6edf3;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 1px;
}

QLabel#subtitle {
    color: #8b949e;
    font-size: 12px;
}

QLabel#dropLabel {
    color: #58a6ff;
    font-size: 15px;
    font-weight: 500;
    border: 2px dashed #30363d;
    border-radius: 16px;
    padding: 40px;
    background-color: rgba(22, 27, 34, 0.6);
}

QLabel#displayLabel {
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
}

QPushButton {
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QPushButton:pressed {
    background-color: #0d419d;
}

QPushButton#primaryBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #238636, stop:1 #2ea043);
    border: none;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #2ea043, stop:1 #3fb950);
}

QPushButton#dangerBtn {
    background-color: #da3633;
    border: none;
    color: #ffffff;
}
QPushButton#dangerBtn:hover {
    background-color: #f85149;
}

QSlider::groove:horizontal {
    border: none;
    height: 6px;
    background: #21262d;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #58a6ff;
    border: none;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::sub-page:horizontal {
    background: #58a6ff;
    border-radius: 3px;
}

QGroupBox {
    color: #8b949e;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #21262d;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 18px;
    background-color: rgba(22, 27, 34, 0.5);
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
}

QLabel#statValue {
    color: #e6edf3;
    font-size: 22px;
    font-weight: 700;
}
QLabel#statLabel {
    color: #8b949e;
    font-size: 11px;
}

QStatusBar {
    background-color: #161b22;
    color: #8b949e;
    font-size: 11px;
    border-top: 1px solid #21262d;
}

QCheckBox {
    color: #8b949e;
    font-size: 12px;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #30363d;
    background-color: #0d1117;
}
QCheckBox::indicator:checked {
    background-color: #58a6ff;
    border-color: #58a6ff;
}

QScrollArea {
    border: none;
    background: transparent;
}
"""


# ──────────────────────────────────────────────
# Stat Card Widget
# ──────────────────────────────────────────────
class StatCard(QFrame):
    """Small card showing a count with a coloured left border."""
    def __init__(self, label: str, color_hex: str, parent=None):
        super().__init__(parent)
        self.setFixedHeight(62)
        self._color_hex = color_hex
        self._apply_style(color_hex)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(1)

        self.value_label = QLabel("0")
        self.value_label.setObjectName("statValue")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.name_label = QLabel(label)
        self.name_label.setObjectName("statLabel")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignLeft)

        layout.addWidget(self.value_label)
        layout.addWidget(self.name_label)

    def _apply_style(self, color_hex):
        self.setStyleSheet(f"""
            QFrame {{
                background-color: rgba(22, 27, 34, 0.7);
                border: 1px solid #21262d;
                border-radius: 8px;
                border-left: 3px solid {color_hex};
            }}
        """)

    def set_value(self, v):
        self.value_label.setText(str(v))

    def set_color(self, color_hex):
        self._color_hex = color_hex
        self._apply_style(color_hex)


# ──────────────────────────────────────────────
# Team Swatch Widget
# ──────────────────────────────────────────────
class TeamSwatch(QFrame):
    """Shows a coloured swatch + label for a detected team."""
    def __init__(self, team_label: str, parent=None):
        super().__init__(parent)
        self.setFixedHeight(44)
        self.setStyleSheet("""
            QFrame {
                background-color: rgba(22, 27, 34, 0.7);
                border: 1px solid #21262d;
                border-radius: 8px;
            }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(10)

        self.swatch = QLabel()
        self.swatch.setFixedSize(24, 24)
        self.swatch.setStyleSheet(
            "border-radius: 4px; background-color: #333;"
        )

        self.text_label = QLabel(team_label)
        self.text_label.setStyleSheet("color: #8b949e; font-size: 12px; font-weight: 600;")

        self.count_label = QLabel("0")
        self.count_label.setStyleSheet("color: #e6edf3; font-size: 16px; font-weight: 700;")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(self.swatch)
        layout.addWidget(self.text_label)
        layout.addStretch()
        layout.addWidget(self.count_label)

    def update_swatch(self, hex_color: str, count: int):
        self.swatch.setStyleSheet(
            f"border-radius: 4px; background-color: {hex_color};"
        )
        self.count_label.setText(str(count))


# ──────────────────────────────────────────────
# Main Window
# ──────────────────────────────────────────────
class FootballDetectionApp(QMainWindow):
    def __init__(self, weights_path: str, initial_conf: float = 0.25):
        super().__init__()
        self.setWindowTitle("⚽ Football Detection Viewer")
        self.setMinimumSize(1100, 750)
        self.setAcceptDrops(True)

        # State
        self.model = YOLO(weights_path)
        self.conf = initial_conf
        self.current_image = None
        self.cap = None
        self.is_video = False
        self.video_playing = False
        self.show_labels = True
        self.show_conf = True
        self.team_mode = True            # team detection on by default
        self.video_fps = 30.0
        self._last_annotated = None

        # Jersey classifier
        self.jersey_clf = JerseyClassifier()

        # Timer for video playback
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)

        self._build_ui()
        self.setStyleSheet(STYLESHEET)
        self.statusBar().showMessage(f"Model loaded: {weights_path}")

    # ── UI construction ─────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        # ── Left: display area ──────────────
        display_container = QVBoxLayout()
        display_container.setSpacing(10)

        # Title row
        title_row = QHBoxLayout()
        title = QLabel("⚽  Football Detection Viewer")
        title.setObjectName("title")
        subtitle = QLabel("YOLOv8 · K-Means Team Detection")
        subtitle.setObjectName("subtitle")
        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(subtitle)
        display_container.addLayout(title_row)

        # Image / video display
        self.display_label = QLabel(
            "Drag & drop an image or video here\nor click \"Open File\" to begin"
        )
        self.display_label.setObjectName("dropLabel")
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.display_label.setMinimumHeight(400)
        display_container.addWidget(self.display_label, stretch=1)

        # Video controls row
        vid_row = QHBoxLayout()
        self.btn_prev = QPushButton("⏮")
        self.btn_prev.setFixedWidth(44)
        self.btn_prev.clicked.connect(self._prev_frame_step)
        self.btn_prev.setEnabled(False)

        self.btn_play = QPushButton("▶  Play")
        self.btn_play.setFixedWidth(100)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setEnabled(False)

        self.btn_next = QPushButton("⏭")
        self.btn_next.setFixedWidth(44)
        self.btn_next.clicked.connect(self._next_frame_step)
        self.btn_next.setEnabled(False)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.valueChanged.connect(self._seek_frame)
        self.frame_slider.setEnabled(False)

        self.frame_info_label = QLabel("0 / 0")
        self.frame_info_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        self.frame_info_label.setFixedWidth(100)
        self.frame_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        vid_row.addWidget(self.btn_prev)
        vid_row.addWidget(self.btn_play)
        vid_row.addWidget(self.btn_next)
        vid_row.addWidget(self.frame_slider, stretch=1)
        vid_row.addWidget(self.frame_info_label)
        display_container.addLayout(vid_row)

        root_layout.addLayout(display_container, stretch=1)

        # ── Right: sidebar ──────────────────
        sidebar = QVBoxLayout()
        sidebar.setSpacing(10)

        # Open / Save buttons
        btn_open = QPushButton("📂  Open File")
        btn_open.setObjectName("primaryBtn")
        btn_open.setFixedHeight(42)
        btn_open.clicked.connect(self._open_file)
        sidebar.addWidget(btn_open)

        self.btn_save = QPushButton("💾  Save Output")
        self.btn_save.setFixedHeight(42)
        self.btn_save.clicked.connect(self._save_output)
        self.btn_save.setEnabled(False)
        sidebar.addWidget(self.btn_save)

        # ── Settings ────────────────────────
        settings_group = QGroupBox("SETTINGS")
        sl = QVBoxLayout(settings_group)
        sl.setSpacing(8)

        # Confidence slider
        conf_row = QHBoxLayout()
        conf_title = QLabel("Confidence Threshold")
        conf_title.setStyleSheet("color: #8b949e; font-size: 12px;")
        self.conf_value_label = QLabel(f"{self.conf:.0%}")
        self.conf_value_label.setStyleSheet(
            "color: #58a6ff; font-size: 13px; font-weight: 700;"
        )
        conf_row.addWidget(conf_title)
        conf_row.addStretch()
        conf_row.addWidget(self.conf_value_label)
        sl.addLayout(conf_row)

        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(5)
        self.conf_slider.setMaximum(95)
        self.conf_slider.setValue(int(self.conf * 100))
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        sl.addWidget(self.conf_slider)

        # Checkboxes
        self.cb_labels = QCheckBox("Show Labels")
        self.cb_labels.setChecked(True)
        self.cb_labels.stateChanged.connect(self._on_toggle_labels)
        sl.addWidget(self.cb_labels)

        self.cb_conf = QCheckBox("Show Confidence")
        self.cb_conf.setChecked(True)
        self.cb_conf.stateChanged.connect(self._on_toggle_conf)
        sl.addWidget(self.cb_conf)

        self.cb_team = QCheckBox("Team Detection (K-Means)")
        self.cb_team.setChecked(True)
        self.cb_team.stateChanged.connect(self._on_toggle_team)
        sl.addWidget(self.cb_team)

        sidebar.addWidget(settings_group)

        # ── Detection stats ─────────────────
        stats_group = QGroupBox("DETECTIONS")
        stl = QVBoxLayout(stats_group)
        stl.setSpacing(4)

        self.stat_cards = {}
        for cls_id, cls_name in CLASS_NAMES.items():
            card = StatCard(cls_name, CLASS_COLORS_HEX[cls_id])
            self.stat_cards[cls_id] = card
            stl.addWidget(card)

        self.total_card = StatCard("Total", "#58a6ff")
        stl.addWidget(self.total_card)

        sidebar.addWidget(stats_group)

        # ── Team stats ──────────────────────
        self.team_group = QGroupBox("TEAMS")
        tl = QVBoxLayout(self.team_group)
        tl.setSpacing(4)

        self.team_swatch_a = TeamSwatch("Team 1")
        self.team_swatch_b = TeamSwatch("Team 2")
        tl.addWidget(self.team_swatch_a)
        tl.addWidget(self.team_swatch_b)

        sidebar.addWidget(self.team_group)
        sidebar.addStretch()

        # Sidebar wrapper
        sidebar_widget = QWidget()
        sidebar_widget.setFixedWidth(260)
        sidebar_widget.setLayout(sidebar)
        root_layout.addWidget(sidebar_widget)

    # ── Drag & Drop ─────────────────────────
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.display_label.setStyleSheet(
                self.display_label.styleSheet()
                + "border-color: #58a6ff;"
            )

    def dragLeaveEvent(self, event):
        self.setStyleSheet(STYLESHEET)

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet(STYLESHEET)
        urls = event.mimeData().urls()
        if urls:
            self._load_file(urls[0].toLocalFile())

    # ── File handling ───────────────────────
    def _open_file(self):
        all_exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS | VIDEO_EXTS))
        img_exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image or Video", "",
            f"All Supported ({all_exts});;"
            f"Images ({img_exts});;"
            f"Videos ({vid_exts})"
        )
        if path:
            self._load_file(path)

    def _load_file(self, path: str):
        ext = Path(path).suffix.lower()
        self._stop_video()
        if ext in IMAGE_EXTS:
            self.is_video = False
            self._load_image(path)
        elif ext in VIDEO_EXTS:
            self.is_video = True
            self._load_video(path)
        else:
            self.statusBar().showMessage(f"Unsupported file type: {ext}")

    # ── Image ───────────────────────────────
    def _load_image(self, path: str):
        self.current_image = cv2.imread(path)
        if self.current_image is None:
            self.statusBar().showMessage(f"Failed to load image: {path}")
            return
        self._enable_video_controls(False)
        self._run_inference_on_frame(self.current_image)
        self.btn_save.setEnabled(True)
        self.statusBar().showMessage(f"Loaded image: {Path(path).name}")

    def _run_inference_image(self):
        """Re-run inference on the current still image (settings changed)."""
        if self.current_image is not None:
            self._run_inference_on_frame(self.current_image)

    # ── Shared inference ────────────────────
    def _run_inference_on_frame(self, frame):
        """Run YOLO + optional team classification on a single frame."""
        results = self.model(frame, verbose=False)
        annotated, counts, team_counts = draw_detections(
            frame, results,
            conf_thresh=self.conf,
            show_labels=self.show_labels,
            show_conf=self.show_conf,
            team_mode=self.team_mode,
            jersey_clf=self.jersey_clf,
        )
        self._show_frame(annotated)
        self._update_stats(counts, team_counts)
        self._last_annotated = annotated

    # ── Video ───────────────────────────────
    def _load_video(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            self.statusBar().showMessage(f"Failed to open video: {path}")
            return
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_slider.setMaximum(max(total_frames - 1, 0))
        self.frame_slider.setValue(0)
        self._enable_video_controls(True)
        self._read_and_infer_frame()
        self.btn_save.setEnabled(True)
        self.statusBar().showMessage(
            f"Loaded video: {Path(path).name}  "
            f"({total_frames} frames @ {self.video_fps:.1f} fps)"
        )

    def _read_and_infer_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return False
        ret, frame = self.cap.read()
        if not ret:
            self._stop_video()
            return False
        self._run_inference_on_frame(frame)
        current = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        total = self.frame_slider.maximum() + 1
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(current)
        self.frame_slider.blockSignals(False)
        self.frame_info_label.setText(f"{current} / {total}")
        return True

    def _next_frame(self):
        if not self._read_and_infer_frame():
            self._stop_video()

    def _toggle_play(self):
        if self.video_playing:
            self._stop_video()
        else:
            self.video_playing = True
            self.btn_play.setText("⏸  Pause")
            self.timer.start(max(int(1000 / self.video_fps), 1))

    def _stop_video(self):
        self.video_playing = False
        self.timer.stop()
        self.btn_play.setText("▶  Play")

    def _next_frame_step(self):
        self._stop_video()
        self._read_and_infer_frame()

    def _prev_frame_step(self):
        self._stop_video()
        if self.cap is None:
            return
        current = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(current - 2, 0))
        self._read_and_infer_frame()

    def _seek_frame(self, value):
        if self.cap is None:
            return
        self._stop_video()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, value)
        self._read_and_infer_frame()

    def _enable_video_controls(self, enabled: bool):
        for w in (self.btn_play, self.btn_prev, self.btn_next, self.frame_slider):
            w.setEnabled(enabled)

    # ── Display helpers ─────────────────────
    def _show_frame(self, cv_img):
        pixmap = cv2_to_qpixmap(cv_img)
        scaled = pixmap.scaled(
            self.display_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.display_label.setPixmap(scaled)
        self.display_label.setObjectName("displayLabel")
        self.display_label.setStyleSheet("")

    def _update_stats(self, counts: dict, team_counts: dict):
        total = 0
        for cls_id, card in self.stat_cards.items():
            c = counts.get(cls_id, 0)
            card.set_value(c)
            total += c
        self.total_card.set_value(total)

        # Team swatches
        if self.team_mode:
            hex_a, hex_b = self.jersey_clf.get_team_display_colors()
            self.team_swatch_a.update_swatch(
                hex_a or "#333", team_counts.get(0, 0)
            )
            self.team_swatch_b.update_swatch(
                hex_b or "#333", team_counts.get(1, 0)
            )
            self.team_group.setVisible(True)
        else:
            self.team_group.setVisible(False)

    # ── Settings callbacks ──────────────────
    def _on_conf_changed(self, value):
        self.conf = value / 100.0
        self.conf_value_label.setText(f"{self.conf:.0%}")
        if not self.is_video and self.current_image is not None:
            self._run_inference_image()

    def _on_toggle_labels(self, state):
        self.show_labels = bool(state)
        if not self.is_video and self.current_image is not None:
            self._run_inference_image()

    def _on_toggle_conf(self, state):
        self.show_conf = bool(state)
        if not self.is_video and self.current_image is not None:
            self._run_inference_image()

    def _on_toggle_team(self, state):
        self.team_mode = bool(state)
        if not self.is_video and self.current_image is not None:
            self._run_inference_image()

    # ── Save ────────────────────────────────
    def _save_output(self):
        if self._last_annotated is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Annotated Output", "output.jpg",
            "JPEG (*.jpg);;PNG (*.png);;All Files (*)",
        )
        if path:
            cv2.imwrite(path, self._last_annotated)
            self.statusBar().showMessage(f"Saved to: {path}")

    # ── Resize ──────────────────────────────
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if (
            not self.is_video
            and self.current_image is not None
            and self._last_annotated is not None
        ):
            self._show_frame(self._last_annotated)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Football Detection Viewer")
    parser.add_argument(
        "--weights", type=str, default=str(DEFAULT_WEIGHTS),
        help="Path to YOLOv8 weights (default: best.pt)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Initial confidence threshold (default: 0.25)",
    )
    args = parser.parse_args()

    if not Path(args.weights).exists():
        print(f"❌  Weights not found: {args.weights}")
        print("   Provide a valid path with --weights <path>")
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0d1117"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e6edf3"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#161b22"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e6edf3"))
    app.setPalette(palette)

    window = FootballDetectionApp(args.weights, args.conf)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
