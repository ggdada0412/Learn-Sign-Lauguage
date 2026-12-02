import os
import math
import time
import urllib.request
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
import customtkinter as ctk
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

from load_how2sign_skeleton import (
    load_sentence_clips,
    load_clip_keypoints,
    DEFAULT_CSV,
    DEFAULT_BASE_DIR,
)
from normalization import normalize_sequence
from test_pipeline import evaluate
from course import load_translations, build_units, PASS_SCORE
import supabase_service as svc

VIDEO_DIR = "val_rgb_front"
MODEL_PATH = os.path.join("models", "holistic_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
             "holistic_landmarker/float16/latest/holistic_landmarker.task")

VIDEO_W, VIDEO_H = 400, 300
COUNTDOWN_SECONDS = 3
SPEEDS = ["0.25x", "0.5x", "0.75x", "1.0x", "1.25x"]
SLICE_MODES = ["完整播放", "切 2 段", "切 3 段", "切 4 段", "自訂每 N 幀"]
FONT = "Microsoft JhengHei UI"

# --------------------------------------------------
# MediaPipe -> OpenPose 67 點 (BODY_25 + 左手 21 + 右手 21)
# --------------------------------------------------
# OpenPose BODY_25 索引 -> MediaPipe Pose 索引 (tuple 代表取兩點中點)
# OpenPose 的 Right/Left 是「人物本身」的左右，與 MediaPipe 相同。
BODY25_FROM_MP = {
    0: 0,             # Nose
    1: (11, 12),      # Neck = 兩肩中點
    2: 12,            # RShoulder
    3: 14,            # RElbow
    4: 16,            # RWrist
    5: 11,            # LShoulder
    6: 13,            # LElbow
    7: 15,            # LWrist
    8: (23, 24),      # MidHip
    9: 24,            # RHip
    10: 26,           # RKnee
    11: 28,           # RAnkle
    12: 23,           # LHip
    13: 25,           # LKnee
    14: 27,           # LAnkle
    15: 5,            # REye
    16: 2,            # LEye
    17: 8,            # REar
    18: 7,            # LEar
    19: 31,           # LBigToe
    20: 31,           # LSmallToe (MediaPipe 無對應，沿用腳尖)
    21: 29,           # LHeel
    22: 32,           # RBigToe
    23: 32,           # RSmallToe
    24: 30,           # RHeel
}

# 繪圖用連線 (OpenPose 67 點索引)
BODY_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
              (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
EDGES = (BODY_EDGES
         + [(25 + a, 25 + b) for a, b in HAND_EDGES]
         + [(46 + a, 46 + b) for a, b in HAND_EDGES])


def mediapipe_to_openpose67(result, width, height):
    """
    將 HolisticLandmarkerResult 轉成 OpenPose 67 點像素座標。
    回傳 (points(67,2), left_valid, right_valid, pose_ok)。
    座標轉成像素以保留長寬比，使肩寬正規化與 OpenPose 資料一致。
    """
    pts = np.zeros((67, 2), dtype=np.float32)
    pose = result.pose_landmarks
    if not pose:
        return pts, False, False, False

    scale = np.array([width, height], dtype=np.float32)

    def p(i):
        return np.array([pose[i].x, pose[i].y], dtype=np.float32) * scale

    for op_idx, mp_idx in BODY25_FROM_MP.items():
        if isinstance(mp_idx, tuple):
            pts[op_idx] = (p(mp_idx[0]) + p(mp_idx[1])) / 2.0
        else:
            pts[op_idx] = p(mp_idx)

    def hand(lms):
        if not lms or len(lms) != 21:
            return None
        return np.array([[l.x, l.y] for l in lms], dtype=np.float32) * scale

    lh = hand(result.left_hand_landmarks)
    rh = hand(result.right_hand_landmarks)
    if lh is not None:
        pts[25:46] = lh
    if rh is not None:
        pts[46:67] = rh
    return pts, lh is not None, rh is not None, True


def draw_skeleton(frame, pts, left_valid, right_valid):
    for a, b in EDGES:
        if (25 <= a < 46 and not left_valid) or (46 <= a < 67 and not right_valid):
            continue
        color = (0, 255, 0) if a < 25 else ((255, 128, 0) if a < 46 else (0, 128, 255))
        cv2.line(frame, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 2)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_landmarker():
    ensure_model()
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def list_available_clips():
    """同時存在於 CSV、val_2D_keypoints 與 val_rgb_front 的 (句子, clip_id)。"""
    clips = load_sentence_clips(DEFAULT_CSV, DEFAULT_BASE_DIR)
    return [(s, c) for s, c in clips
            if os.path.exists(os.path.join(VIDEO_DIR, c + ".mp4"))]


def list_all_clips():
    """CSV 中本機有骨架資料的全部 (句子, clip_id)，維持資料集原本順序。"""
    return load_sentence_clips(DEFAULT_CSV, DEFAULT_BASE_DIR)


def render_skeleton_frame(pts, left_valid, right_valid):
    """把一幀「肩寬正規化」座標畫成骨架圖 (RGB)，用於本機沒有老師影片時的示範。"""
    img = np.full((VIDEO_H, VIDEO_W, 3), (28, 28, 34), dtype=np.uint8)
    origin = np.array([VIDEO_W / 2, 95.0])
    scale = 80.0
    xy = pts * scale + origin

    def pt(i):
        return int(xy[i][0]), int(xy[i][1])

    for a, b in EDGES:
        if (25 <= a < 46 and not left_valid) or (46 <= a < 67 and not right_valid):
            continue
        color = (90, 220, 120) if a < 25 else ((255, 165, 60) if a < 46 else (70, 160, 255))
        cv2.line(img, pt(a), pt(b), color, 2, cv2.LINE_AA)
    cv2.circle(img, pt(0), 14, (90, 220, 120), 2, cv2.LINE_AA)
    cv2.putText(img, "SKELETON", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 150), 1)
    return img


def fit_to_panel(frame):
    h, w = frame.shape[:2]
    s = min(VIDEO_W / w, VIDEO_H / h)
    return cv2.resize(frame, (int(w * s), int(h * s)))


def to_ctk_image(rgb):
    pil = Image.fromarray(rgb)
    return ctk.CTkImage(light_image=pil, dark_image=pil, size=(pil.width, pil.height))


def grade(score):
    if score >= 85:
        return "太棒了！"
    if score >= 70:
        return "不錯喔"
    if score >= 50:
        return "再加油"
    return "多練習幾次"


def score_color(score):
    if score >= PASS_SCORE:
        return "#2fa84f"
    if score >= 50:
        return "#e0912f"
    return "#d9534f"


def slice_ranges(total, mode, custom_n=50):
    """回傳 [(起, 迄), ...]，幀編號從 1 起算，含頭尾。"""
    if total <= 0:
        return []
    if mode.startswith("完整"):
        return [(1, total)]
    if mode.startswith("切"):
        n = int(mode.split()[1])
        size = math.ceil(total / n)
    else:
        size = max(5, int(custom_n))
    return [(s, min(total, s + size - 1)) for s in range(1, total + 1, size)]


# --------------------------------------------------
# 老師影片播放器 (全部幀載入記憶體，以時間推進幀位置)
# --------------------------------------------------
class TeacherPlayer:
    def __init__(self):
        self.frames = []
        self.fps = 24.0
        self.total = 0
        self.pos = 0.0
        self.playing = True
        self.speed = 1.0
        self.lo = 0
        self.hi = 0
        self.last = None
        self.shown = -1

    def load(self, path):
        cap = cv2.VideoCapture(path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fit_to_panel(f), cv2.COLOR_BGR2RGB))
        cap.release()
        self.frames = frames
        self.total = len(frames)
        self.reset()

    def load_skeleton(self, seq, lv, rv, indices, fps=24.0):
        """沒有老師影片時，用 OpenPose 骨架資料繪製示範動畫 (依原始幀編號補齊成完整幀數)。"""
        self.fps = fps
        rendered = [render_skeleton_frame(seq[k], lv[k], rv[k]) for k in range(len(seq))]
        total = int(indices.max()) + 1
        src = np.clip(np.searchsorted(indices, np.arange(total), side="right") - 1,
                      0, len(seq) - 1)
        self.frames = [rendered[k] for k in src]
        self.total = total
        self.reset()

    def reset(self):
        self.lo, self.hi = 0, max(0, self.total - 1)
        self.pos = 0.0
        self.playing = True
        self.last = None
        self.shown = -1

    @property
    def duration(self):
        return self.total / self.fps if self.fps else 0.0

    @property
    def index(self):
        return max(0, min(int(self.pos), self.total - 1))

    def set_range(self, start1, end1):
        """設定循環區間 (1 起算、含頭尾)。"""
        self.lo = max(0, start1 - 1)
        self.hi = min(self.total - 1, end1 - 1)
        if not (self.lo <= self.pos <= self.hi + 0.999):
            self.pos = float(self.lo)
        self.shown = -1

    def seek(self, index1):
        self.pos = float(max(0, min(self.total - 1, index1 - 1)))
        self.shown = -1

    def step(self, delta):
        self.playing = False
        idx = int(self.pos) + delta
        span = self.hi - self.lo + 1
        self.pos = float(self.lo + (idx - self.lo) % span)
        self.shown = -1

    def advance(self, now):
        """依時間推進；回傳是否需要重畫。"""
        if self.last is None:
            self.last = now
        dt = min(now - self.last, 0.25)
        self.last = now
        if self.total == 0:
            return False
        if self.playing:
            self.pos += dt * self.fps * self.speed
            if self.pos >= self.hi + 1 or self.pos < self.lo:
                span = self.hi - self.lo + 1
                self.pos = self.lo + ((self.pos - self.lo) % span)
        idx = self.index
        changed = idx != self.shown
        self.shown = idx
        return changed


# --------------------------------------------------
# 主視窗
# --------------------------------------------------
class ProgressView:
    """目前登入使用者的進度快取 ({clip_id: 紀錄})，實際儲存由 supabase_service 負責。"""

    def __init__(self, data=None):
        self.data = dict(data or {})

    def best(self, clip_id):
        return float(self.data.get(clip_id, {}).get("best_score", 0.0))

    def attempts(self, clip_id):
        return int(self.data.get(clip_id, {}).get("attempts", 0))

    def passed(self, clip_id):
        return self.best(clip_id) >= PASS_SCORE

    def update(self, clip_id, entry):
        self.data[clip_id] = entry

    def record_local(self, clip_id, unit_name, score):
        """雲端儲存失敗時，至少讓本次畫面上的進度保持一致。"""
        old = self.data.get(clip_id, {})
        self.data[clip_id] = {"unit_name": unit_name,
                              "best_score": max(self.best(clip_id), float(score)),
                              "attempts": int(old.get("attempts", 0)) + 1}


# --------------------------------------------------
# 登入 / 註冊畫面
# --------------------------------------------------
class LoginView(ctk.CTkFrame):
    def __init__(self, master, on_success):
        super().__init__(master, corner_radius=0, fg_color=("gray90", "gray12"))
        self.on_success = on_success
        self.mode = "login"

        self.badge = ctk.CTkLabel(self, text="", corner_radius=12, height=28, padx=12,
                                  font=ctk.CTkFont(FONT, 12, "bold"), text_color="white")
        self.badge.place(relx=1.0, x=-16, y=16, anchor="ne")

        card = ctk.CTkFrame(self, width=420, height=500, corner_radius=18)
        card.place(relx=0.5, rely=0.5, anchor="center")
        card.grid_propagate(False)
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(card, text="手語學習系統", font=ctk.CTkFont(FONT, 28, "bold")).grid(
            row=0, column=0, pady=(30, 2))
        ctk.CTkLabel(card, text="登入後開始練習，進度會綁定你的帳號",
                     text_color=("gray30", "gray70"), font=ctk.CTkFont(FONT, 13)).grid(
            row=1, column=0, pady=(0, 16))
        self.seg = ctk.CTkSegmentedButton(card, values=["登入", "註冊新帳號"], command=self._switch,
                                          font=ctk.CTkFont(FONT, 14))
        self.seg.set("登入")
        self.seg.grid(row=2, column=0, padx=36, pady=(0, 16), sticky="ew")

        self.email = ctk.CTkEntry(card, placeholder_text="Email", height=40)
        self.email.grid(row=3, column=0, padx=36, pady=6, sticky="ew")
        self.name = ctk.CTkEntry(card, placeholder_text="顯示暱稱（註冊時使用）", height=40)
        self.name.grid(row=4, column=0, padx=36, pady=6, sticky="ew")
        self.password = ctk.CTkEntry(card, placeholder_text="密碼（至少 6 個字元）", show="●", height=40)
        self.password.grid(row=5, column=0, padx=36, pady=6, sticky="ew")
        self.message = ctk.CTkLabel(card, text="", wraplength=340, text_color="#d9534f",
                                    font=ctk.CTkFont(FONT, 13))
        self.message.grid(row=6, column=0, padx=36, pady=(8, 0))
        self.submit_btn = ctk.CTkButton(card, text="登入", height=42,
                                        font=ctk.CTkFont(FONT, 15, "bold"), command=self.submit)
        self.submit_btn.grid(row=7, column=0, padx=36, pady=(12, 8), sticky="ew")
        self.hint = ctk.CTkLabel(card, text="", wraplength=340, justify="center",
                                 text_color=("gray40", "gray60"), font=ctk.CTkFont(FONT, 11))
        self.hint.grid(row=8, column=0, padx=36, pady=(4, 0))
        for e in (self.email, self.name, self.password):
            e.bind("<Return>", lambda _e: self.submit())
        self.name.grid_remove()
        self.refresh_status()

    def refresh_status(self):
        cloud = svc.get_mode() == svc.MODE_SUPABASE
        self.badge.configure(text=("● " + svc.status_text()),
                             fg_color="#2fa84f" if cloud else "#c77d1a")
        self.hint.configure(text="" if cloud else
                            "目前為本機測試模式：帳號與進度只儲存在這台電腦。\n"
                            "在 .env 填入 Supabase 金鑰後會自動切換為雲端。")

    def _switch(self, value):
        self.mode = "login" if value == "登入" else "register"
        self.seg.set(value)
        self.submit_btn.configure(text="登入" if self.mode == "login" else "建立帳號")
        if self.mode == "register":
            self.name.grid()
        else:
            self.name.grid_remove()
        self.message.configure(text="")

    def _show(self, text, ok=False):
        self.message.configure(text=text, text_color="#2fa84f" if ok else "#d9534f")

    def submit(self):
        email, pw, name = self.email.get(), self.password.get(), self.name.get()
        try:
            if self.mode == "login":
                session = svc.login_user(email, pw)
            else:
                session = svc.register_user(email, pw, name)
        except svc.NeedsConfirmation as exc:
            self._switch("登入")
            self._show(str(exc), ok=True)
            return
        except svc.AuthError as exc:
            self._show(str(exc))
            return
        self.password.delete(0, "end")
        self._show("")
        self.on_success(session)

    def reset(self):
        for e in (self.email, self.name, self.password):
            e.delete(0, "end")
        self._switch("登入")
        self.refresh_status()


# --------------------------------------------------
# 主視窗
# --------------------------------------------------
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("手語學習系統")
        self.geometry("1320x900")
        self.minsize(1180, 760)

        clips = list_all_clips()
        if not clips:
            messagebox.showerror("錯誤", "找不到可用的句子資料 (CSV 與 val_2D_keypoints)。")
            self.after(10, self.destroy)
            return

        self.sentences = {c: s for s, c in clips}
        self.translations = load_translations()
        self.units = build_units([(c, s) for s, c in clips])
        self.order = [c[0] for u in self.units for c in u["clips"]]
        self.unit_of = {c[0]: u["name"] for u in self.units for c in u["clips"]}
        self.unit_index_of = {c[0]: i for i, u in enumerate(self.units) for c in u["clips"]}
        self.current_unit = 0
        self.user = None
        self.progress = ProgressView()

        self.landmarker = create_landmarker()
        self.last_ts = 0
        self.frame_size = (0, 0)

        self.player = TeacherPlayer()
        self.clip_id = None
        self.teacher_seq = self.teacher_left = self.teacher_right = None
        self.slices = []
        self.active_slice = None
        self.last_result = None

        self.cam = None
        self.cam_tried = False
        self.sim_cap = None
        self.sim_first_frame = None
        self.sim_frames_read = 0
        self.sim_fps = 30.0

        self.phase = "idle"      # idle / countdown / recording
        self.countdown_end = 0.0
        self.record_start = 0.0
        self.rec = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.app_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self._build_ui()
        self.login_view = LoginView(self, self._on_login)
        self.login_view.grid(row=0, column=0, sticky="nsew")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._tick_teacher()
        self._tick_student()

    # ---------- 登入 / 登出 ----------
    def _on_login(self, session):
        self.user = session
        try:
            data = svc.get_user_progress(session.user_id)
        except svc.AuthError as exc:
            data = {}
            messagebox.showwarning("讀取進度失敗", str(exc))
        self.progress = ProgressView(data)
        self.hi_label.configure(text=f"Hi, {session.display_name}")
        self.mode_label.configure(text=svc.status_text())
        self.login_view.grid_remove()
        self.app_frame.grid(row=0, column=0, sticky="nsew")
        self.show_unit(0)

    def logout(self):
        if self.phase != "idle":
            self.status_label.configure(text="錄製中無法登出")
            return
        svc.logout_user()
        self.user = None
        self.progress = ProgressView()
        self.player.playing = False
        self.last_result = None
        self.app_frame.grid_remove()
        self.login_view.reset()
        self.login_view.grid(row=0, column=0, sticky="nsew")

    def _save_progress(self, score):
        unit = self.unit_of[self.clip_id]
        try:
            entry = svc.save_user_progress(self.user.user_id, self.clip_id, unit, score)
            self.progress.update(self.clip_id, entry)
        except svc.AuthError as exc:
            self.progress.record_local(self.clip_id, unit, score)
            self.status_label.configure(text=f"進度未能同步：{exc}")

    # ---------- UI ----------
    def _build_ui(self):
        f = self.app_frame
        f.grid_columnconfigure(1, weight=1)
        f.grid_rowconfigure(0, weight=1)
        self._build_sidebar(f)
        self.main = ctk.CTkScrollableFrame(f, fg_color="transparent")
        self.main.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        self.main.grid_columnconfigure(0, weight=1)
        self._build_topbar(self.main)
        self._build_steps(self.main)
        self._build_info(self.main)
        self._build_media(self.main)
        self._build_diag(self.main)

    def _build_topbar(self, parent):
        bar = ctk.CTkFrame(parent, corner_radius=12)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        bar.grid_columnconfigure(1, weight=1)
        self.hi_label = ctk.CTkLabel(bar, text="Hi,", font=ctk.CTkFont(FONT, 17, "bold"))
        self.hi_label.grid(row=0, column=0, padx=16, pady=10, sticky="w")
        self.mode_label = ctk.CTkLabel(bar, text="", font=ctk.CTkFont(FONT, 12),
                                       text_color=("gray30", "gray70"))
        self.mode_label.grid(row=0, column=1, padx=8, sticky="e")
        ctk.CTkButton(bar, text="登出", width=70, fg_color="gray40", command=self.logout).grid(
            row=0, column=2, padx=(4, 12), pady=8)

    def _build_sidebar(self, parent):
        side = ctk.CTkFrame(parent, width=330, corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.grid_rowconfigure(2, weight=1)
        side.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(side, text="手語學習系統", font=ctk.CTkFont(FONT, 22, "bold")).grid(
            row=0, column=0, padx=16, pady=(16, 8), sticky="w")

        # 單元切換器：每個單元一張卡片，顯示完成進度
        cards = ctk.CTkFrame(side, fg_color="transparent")
        cards.grid(row=1, column=0, sticky="ew", padx=10)
        cards.grid_columnconfigure(0, weight=1)
        self.unit_cards = []
        for i, u in enumerate(self.units):
            btn = ctk.CTkButton(cards, text="", height=56, anchor="w", corner_radius=10,
                                font=ctk.CTkFont(FONT, 14, "bold"),
                                command=lambda k=i: self.show_unit(k))
            btn.grid(row=2 * i, column=0, sticky="ew", pady=(6, 0))
            bar = ctk.CTkProgressBar(cards, height=8)
            bar.grid(row=2 * i + 1, column=0, sticky="ew", padx=10, pady=(2, 0))
            self.unit_cards.append((btn, bar))

        self.course_list = ctk.CTkScrollableFrame(side, fg_color="transparent")
        self.course_list.grid(row=2, column=0, sticky="nsew", padx=4, pady=(10, 0))
        self.clip_buttons = {}
        self.theme_switch = ctk.CTkSwitch(side, text="深色模式", command=self._toggle_theme)
        self.theme_switch.select()
        self.theme_switch.grid(row=3, column=0, padx=16, pady=12, sticky="w")

    def _toggle_theme(self):
        ctk.set_appearance_mode("dark" if self.theme_switch.get() else "light")

    def _build_steps(self, parent):
        bar = ctk.CTkFrame(parent, corner_radius=12)
        bar.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        for i in range(3):
            bar.grid_columnconfigure(i, weight=1)
        titles = ["① 觀察與拆解", "② 實戰比劃錄製", "③ AI 診斷與複習"]
        self.step_labels = []
        for i, t in enumerate(titles):
            lab = ctk.CTkLabel(bar, text=t, corner_radius=18, height=36,
                               font=ctk.CTkFont(FONT, 14, "bold"))
            lab.grid(row=0, column=i, padx=8, pady=8, sticky="ew")
            self.step_labels.append(lab)

    def set_step(self, step):
        for i, lab in enumerate(self.step_labels):
            if i + 1 == step:
                lab.configure(fg_color="#1f6aa5", text_color="white")
            else:
                lab.configure(fg_color=("gray80", "gray25"), text_color=("gray30", "gray70"))

    def _build_info(self, parent):
        card = ctk.CTkFrame(parent, corner_radius=12)
        card.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        card.grid_columnconfigure(0, weight=1)
        self.unit_var = ctk.CTkLabel(card, text="", anchor="w", text_color="#4fa3e0",
                                     font=ctk.CTkFont(FONT, 12, "bold"))
        self.unit_var.grid(row=0, column=0, padx=16, pady=(10, 0), sticky="w")
        self.zh_label = ctk.CTkLabel(card, text="", anchor="w", justify="left", wraplength=900,
                                     font=ctk.CTkFont(FONT, 20, "bold"))
        self.zh_label.grid(row=1, column=0, padx=16, pady=(2, 0), sticky="w")
        self.en_label = ctk.CTkLabel(card, text="", anchor="w", justify="left", wraplength=900,
                                     text_color=("gray30", "gray70"), font=ctk.CTkFont(FONT, 13))
        self.en_label.grid(row=2, column=0, padx=16, sticky="w")
        self.note_label = ctk.CTkLabel(card, text="", anchor="w", justify="left", wraplength=900,
                                       font=ctk.CTkFont(FONT, 13))
        self.note_label.grid(row=3, column=0, padx=16, pady=(4, 10), sticky="w")

    def _build_media(self, parent):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        row.grid_columnconfigure((0, 1), weight=1, uniform="media")

        # --- 老師卡片 ---
        t = ctk.CTkFrame(row, corner_radius=12)
        t.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.teacher_title = ctk.CTkLabel(t, text="老師示範", font=ctk.CTkFont(FONT, 15, "bold"))
        self.teacher_title.pack(anchor="w", padx=12, pady=(8, 4))
        self.teacher_label = ctk.CTkLabel(t, text="載入中…", width=VIDEO_W, height=VIDEO_H,
                                          fg_color="black", text_color="white", corner_radius=8)
        self.teacher_label.pack(padx=12)

        ctrl = ctk.CTkFrame(t, fg_color="transparent")
        ctrl.pack(fill="x", padx=12, pady=(6, 0))
        self.prev_btn = ctk.CTkButton(ctrl, text="◀ 上一幀", width=80, command=lambda: self._step(-1))
        self.prev_btn.pack(side="left")
        self.play_btn = ctk.CTkButton(ctrl, text="⏸ 暫停", width=80, command=self.toggle_play)
        self.play_btn.pack(side="left", padx=6)
        self.next_btn = ctk.CTkButton(ctrl, text="下一幀 ▶", width=80, command=lambda: self._step(1))
        self.next_btn.pack(side="left")
        self.replay_btn = ctk.CTkButton(ctrl, text="重播", width=60, command=self.replay_teacher)
        self.replay_btn.pack(side="left", padx=6)
        self.frame_label = ctk.CTkLabel(ctrl, text="Frame 0 / 0", font=ctk.CTkFont(FONT, 13))
        self.frame_label.pack(side="right")

        self.frame_slider = ctk.CTkSlider(t, from_=1, to=2, command=self._on_slider)
        self.frame_slider.pack(fill="x", padx=12, pady=(6, 2))

        sp = ctk.CTkFrame(t, fg_color="transparent")
        sp.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(sp, text="倍速", font=ctk.CTkFont(FONT, 13)).pack(side="left", padx=(0, 6))
        self.speed_btn = ctk.CTkSegmentedButton(sp, values=SPEEDS, command=self._on_speed)
        self.speed_btn.set("1.0x")
        self.speed_btn.pack(side="left", fill="x", expand=True)

        sl = ctk.CTkFrame(t, fg_color="transparent")
        sl.pack(fill="x", padx=12, pady=2)
        ctk.CTkLabel(sl, text="分段", font=ctk.CTkFont(FONT, 13)).pack(side="left", padx=(0, 6))
        self.slice_menu = ctk.CTkOptionMenu(sl, values=SLICE_MODES, width=130,
                                            command=lambda _v: self._rebuild_slices())
        self.slice_menu.pack(side="left")
        self.custom_entry = ctk.CTkEntry(sl, width=56, placeholder_text="50")
        self.custom_entry.insert(0, "50")
        self.custom_entry.pack(side="left", padx=6)
        self.custom_entry.bind("<Return>", lambda e: self._on_custom_entry())
        self.custom_entry.bind("<FocusOut>", lambda e: self._on_custom_entry())
        ctk.CTkLabel(sl, text="幀 / 段", font=ctk.CTkFont(FONT, 12)).pack(side="left")

        self.slice_frame = ctk.CTkFrame(t, fg_color="transparent")
        self.slice_frame.pack(fill="x", padx=12, pady=2)
        self.range_label = ctk.CTkLabel(t, text="", anchor="w", text_color="#4fa3e0",
                                        font=ctk.CTkFont(FONT, 12))
        self.range_label.pack(fill="x", padx=14, pady=(0, 10))

        # --- 學生卡片 ---
        s = ctk.CTkFrame(row, corner_radius=12)
        s.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        ctk.CTkLabel(s, text="學生練習", font=ctk.CTkFont(FONT, 15, "bold")).pack(
            anchor="w", padx=12, pady=(8, 4))
        self.student_label = ctk.CTkLabel(
            s, text="看懂動作後，按「開始比劃」\n（進入步驟 2 時才會開啟攝影機）",
            width=VIDEO_W, height=VIDEO_H, fg_color="black", text_color="white",
            corner_radius=8, font=ctk.CTkFont(FONT, 14))
        self.student_label.pack(padx=12)
        self.status_label = ctk.CTkLabel(s, text="", font=ctk.CTkFont(FONT, 13), text_color="#e0912f")
        self.status_label.pack(pady=(8, 2))
        btns = ctk.CTkFrame(s, fg_color="transparent")
        btns.pack(pady=4)
        self.start_btn = ctk.CTkButton(btns, text="開始比劃（3秒倒數）", height=40, width=200,
                                       font=ctk.CTkFont(FONT, 15, "bold"),
                                       command=self.start_practice)
        self.start_btn.grid(row=0, column=0, padx=4)
        self.sim_btn = ctk.CTkButton(btns, text="載入影片檔模擬比劃", height=40,
                                     fg_color="gray40", command=self.load_sim_video)
        self.sim_btn.grid(row=0, column=1, padx=4)
        self.sim_btn.grid_remove()

    def _build_diag(self, parent):
        card = ctk.CTkFrame(parent, corner_radius=12)
        card.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        card.grid_columnconfigure(1, weight=1)
        card.grid_columnconfigure(2, weight=1)
        ctk.CTkLabel(card, text="AI 診斷", font=ctk.CTkFont(FONT, 15, "bold")).grid(
            row=0, column=0, columnspan=3, padx=12, pady=(8, 0), sticky="w")

        left = ctk.CTkFrame(card, fg_color="transparent")
        left.grid(row=1, column=0, padx=16, pady=8, sticky="n")
        self.score_label = ctk.CTkLabel(left, text="--", font=ctk.CTkFont(FONT, 64, "bold"))
        self.score_label.pack()
        self.grade_label = ctk.CTkLabel(left, text="完成比劃後會顯示診斷",
                                        font=ctk.CTkFont(FONT, 15), wraplength=170)
        self.grade_label.pack()
        self.best_label = ctk.CTkLabel(left, text="", font=ctk.CTkFont(FONT, 12),
                                       text_color=("gray30", "gray70"))
        self.best_label.pack(pady=(4, 0))

        mid = ctk.CTkFrame(card, fg_color="transparent")
        mid.grid(row=1, column=1, padx=8, pady=8, sticky="nsew")
        mid.grid_columnconfigure(1, weight=1)
        self.metric_bars = {}
        for r, (key, name) in enumerate([("left", "左手準確度"), ("right", "右手準確度"),
                                         ("trajectory", "動作軌跡"), ("rhythm", "時間節奏")]):
            ctk.CTkLabel(mid, text=name, width=84, anchor="w", font=ctk.CTkFont(FONT, 13)).grid(
                row=r, column=0, pady=6, sticky="w")
            bar = ctk.CTkProgressBar(mid, height=14)
            bar.set(0)
            bar.grid(row=r, column=1, padx=8, sticky="ew")
            val = ctk.CTkLabel(mid, text="--", width=70, anchor="e", font=ctk.CTkFont(FONT, 12))
            val.grid(row=r, column=2)
            self.metric_bars[key] = (bar, val)

        self.tips_label = ctk.CTkLabel(card, text="", anchor="nw", justify="left", wraplength=330,
                                       font=ctk.CTkFont(FONT, 13))
        self.tips_label.grid(row=1, column=2, padx=12, pady=8, sticky="nsew")

        act = ctk.CTkFrame(card, fg_color="transparent")
        act.grid(row=2, column=0, columnspan=3, pady=(0, 10))
        self.review_btn = ctk.CTkButton(act, text="↻ 重看失分片段", state="disabled",
                                        command=self.review_worst)
        self.review_btn.pack(side="left", padx=6)
        self.retry_btn = ctk.CTkButton(act, text="再練一次", state="disabled",
                                       command=self.start_practice)
        self.retry_btn.pack(side="left", padx=6)
        self.next_lesson_btn = ctk.CTkButton(act, text="下一課 ▶", state="disabled",
                                             fg_color="#2fa84f", hover_color="#278a42",
                                             command=self.next_lesson)
        self.next_lesson_btn.pack(side="left", padx=6)

    # ---------- 課程 / 側邊欄 ----------
    def show_unit(self, index, select_first=True):
        """切換到指定單元：重建該單元的句子清單，並(預設)選取第一個尚未通關的句子。"""
        if self.phase != "idle" or not (0 <= index < len(self.units)):
            return
        self.current_unit = index
        for w in self.course_list.winfo_children():
            w.destroy()
        try:
            self.course_list._parent_canvas.yview_moveto(0.0)
        except Exception:
            pass
        self.clip_buttons = {}
        for n, (clip_id, _sentence) in enumerate(self.units[index]["clips"], 1):
            b = ctk.CTkButton(self.course_list, text="", anchor="w", height=32,
                              fg_color="transparent", border_width=1,
                              text_color=("gray10", "gray90"), font=ctk.CTkFont(FONT, 12),
                              command=lambda c=clip_id: self.select_clip(c))
            b.pack(fill="x", padx=6, pady=2)
            self.clip_buttons[clip_id] = b
        if select_first:
            ids = [c[0] for c in self.units[index]["clips"]]
            target = next((c for c in ids if not self.progress.passed(c)), ids[0])
            self.select_clip(target)
        else:
            self.refresh_sidebar()

    def refresh_sidebar(self):
        for i, u in enumerate(self.units):
            ids = [c[0] for c in u["clips"]]
            done = sum(1 for c in ids if self.progress.passed(c))
            btn, bar = self.unit_cards[i]
            btn.configure(text=f"{u['name']}\n已完成 {done} / {len(ids)} 句（≥{PASS_SCORE:.0f} 分）",
                          fg_color=("#1f6aa5" if i == self.current_unit else ("gray70", "gray30")))
            bar.set(done / len(ids))
        for clip_id, btn in self.clip_buttons.items():
            best = self.progress.best(clip_id)
            mark = "✅" if self.progress.passed(clip_id) else "⬜"
            tr = self.translations.get(clip_id, {}).get("zh_tw") or self.sentences[clip_id]
            short = tr if len(tr) <= 10 else tr[:10] + "…"
            score = f"{best:.0f}" if self.progress.attempts(clip_id) else "—"
            no = self.order.index(clip_id) + 1
            btn.configure(text=f"{no:>2}. {mark} {short}  [{score}]",
                          fg_color=("#cfe3f5", "#1f4e79") if clip_id == self.clip_id else "transparent")

    def select_clip(self, clip_id):
        if self.phase != "idle":
            return
        if self.unit_index_of[clip_id] != self.current_unit or not self.clip_buttons:
            self.show_unit(self.unit_index_of[clip_id], select_first=False)
        self.clip_id = clip_id
        sentence = self.sentences[clip_id]
        tr = self.translations.get(clip_id, {})
        self.unit_var.configure(
            text=f"{self.unit_of[clip_id]}　第 {self.order.index(clip_id) + 1} / {len(self.order)} 句")
        self.zh_label.configure(text=tr.get("zh_tw", "（尚無翻譯）"))
        self.en_label.configure(text=sentence)
        note = tr.get("note", "")
        self.note_label.configure(text=f"學習提示：{note}" if note else "")

        self.teacher_label.configure(text="載入中…")
        self.update_idletasks()
        self.teacher_seq, self.teacher_left, self.teacher_right, indices = load_clip_keypoints(
            os.path.join(DEFAULT_BASE_DIR, clip_id), return_indices=True)
        video = os.path.join(VIDEO_DIR, clip_id + ".mp4")
        if os.path.exists(video):
            self.player.load(video)
            self.teacher_title.configure(text="老師示範")
        else:
            self.player.load_skeleton(self.teacher_seq, self.teacher_left, self.teacher_right,
                                      indices)
            self.teacher_title.configure(text="老師示範（骨架動畫：本機沒有這句的影片）")
        self.frame_slider.configure(from_=1, to=max(2, self.player.total),
                                    number_of_steps=max(1, self.player.total - 1))
        self.speed_btn.set("1.0x")
        self.player.speed = 1.0
        self.slice_menu.set(SLICE_MODES[0])
        self._rebuild_slices()
        self.play_btn.configure(text="⏸ 暫停")
        self.reset_result()
        self.set_step(1)
        self.status_label.configure(text="")
        idx = self.order.index(clip_id)
        self.next_lesson_btn.configure(state="normal" if idx + 1 < len(self.order) else "disabled")
        self.refresh_sidebar()

    def next_lesson(self):
        idx = self.order.index(self.clip_id)
        if idx + 1 < len(self.order):
            self.select_clip(self.order[idx + 1])

    # ---------- 老師播放控制 ----------
    def _locked(self):
        return self.phase != "idle"

    def toggle_play(self):
        if self._locked():
            return
        self.player.playing = not self.player.playing
        self.play_btn.configure(text="⏸ 暫停" if self.player.playing else "▶ 播放")

    def _step(self, delta):
        if self._locked():
            return
        self.player.step(delta)
        self.play_btn.configure(text="▶ 播放")

    def replay_teacher(self):
        if self._locked():
            return
        self.player.pos = float(self.player.lo)
        self.player.playing = True
        self.player.shown = -1
        self.play_btn.configure(text="⏸ 暫停")

    def _on_slider(self, value):
        if self._locked():
            return
        idx = int(round(value))
        if not (self.player.lo + 1 <= idx <= self.player.hi + 1):
            self.slice_menu.set(SLICE_MODES[0])
            self._rebuild_slices()
        self.player.seek(idx)

    def _on_speed(self, value):
        if self._locked():
            self.speed_btn.set("1.0x")
            return
        self.player.speed = float(value.rstrip("x"))

    def _custom_n(self):
        try:
            return max(5, int(self.custom_entry.get()))
        except ValueError:
            return 50

    def _on_custom_entry(self):
        if self.slice_menu.get().startswith("自訂"):
            self._rebuild_slices()

    def _rebuild_slices(self):
        if self._locked():
            return
        mode = self.slice_menu.get()
        self.slices = slice_ranges(self.player.total, mode, self._custom_n())
        for w in self.slice_frame.winfo_children():
            w.destroy()
        self.slice_buttons = []
        if mode.startswith("完整"):
            self.active_slice = None
            self.player.set_range(1, self.player.total)
            self._update_range_label()
            return
        for i, (a, b) in enumerate(self.slices):
            btn = ctk.CTkButton(self.slice_frame, text=f"片段 {i + 1}：{a}–{b} 幀", width=120,
                                height=28, font=ctk.CTkFont(FONT, 12),
                                command=lambda k=i: self.play_slice(k))
            btn.grid(row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")
            self.slice_buttons.append(btn)
        self.play_slice(0)

    def play_slice(self, k):
        if self._locked() or k >= len(self.slices):
            return
        self.active_slice = k
        a, b = self.slices[k]
        self.player.set_range(a, b)
        self.player.pos = float(a - 1)
        self.player.playing = True
        self.play_btn.configure(text="⏸ 暫停")
        for i, btn in enumerate(self.slice_buttons):
            btn.configure(fg_color=("#1f6aa5" if i == k else ("#3b8ed0", "#1f6aa5")))
            btn.configure(border_width=2 if i == k else 0, border_color="white")
        self._update_range_label()

    def _update_range_label(self, custom=None):
        a, b = self.player.lo + 1, self.player.hi + 1
        full = (a == 1 and b == self.player.total)
        what = custom or ("完整影片" if full else f"片段循環")
        self.range_label.configure(text=f"循環範圍：{what}（第 {a}–{b} 幀，{self.player.speed:g}x）")

    def _tick_teacher(self):
        if self.player.total:
            if self.player.advance(time.monotonic()):
                idx = self.player.index
                img = to_ctk_image(self.player.frames[idx])
                self.teacher_label.configure(image=img, text="")
                self.teacher_label.image = img
                self.frame_label.configure(text=f"Frame {idx + 1} / {self.player.total}")
                self.frame_slider.set(idx + 1)
        self.after(15, self._tick_teacher)

    # ---------- 攝影機 ----------
    def _open_camera(self):
        self.cam_tried = True
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened() and cap.read()[0]:
            self.cam = cap
            self.sim_btn.grid_remove()
        else:
            if cap is not None:
                cap.release()
            self.cam = None
            self.sim_btn.grid()
            self.student_label.configure(
                text="未偵測到攝影機\n請按「載入影片檔模擬比劃」\n用影片檔測試流程")

    def load_sim_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if not path:
            return
        cap = cv2.VideoCapture(path)
        ok, first = cap.read()
        if not ok:
            messagebox.showerror("錯誤", "無法讀取該影片檔。")
            return
        if self.sim_cap is not None:
            self.sim_cap.release()
        self.sim_cap = cap
        self.sim_first_frame = first
        self.sim_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.status_label.configure(text="已載入模擬影片，可按「開始比劃」")

    def _source_ready(self):
        return self.cam is not None or self.sim_cap is not None

    # ---------- 學生 ----------
    def _read_student_frame(self):
        """回傳 BGR 畫面或 None (影片檔模擬時 EOF)。"""
        if self.cam is not None:
            ok, frame = self.cam.read()
            return frame if ok else None
        if self.sim_cap is not None:
            if self.phase == "countdown":
                return self.sim_first_frame.copy()
            ok, frame = self.sim_cap.read()
            if ok:
                self.sim_frames_read += 1
                return frame
            if self.phase == "recording":
                return None
            self.sim_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.sim_cap.read()
            return frame if ok else None
        return None

    def reset_landmarker(self):
        """畫面來源或解析度改變時重建偵測器 (MediaPipe 串流中途換解析度會出錯)。"""
        try:
            self.landmarker.close()
        except Exception:
            pass
        self.landmarker = create_landmarker()
        self.last_ts = 0

    def _detect(self, frame):
        h, w = frame.shape[:2]
        if (h, w) != self.frame_size:
            self.frame_size = (h, w)
            self.reset_landmarker()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self.last_ts = max(self.last_ts + 1, int(time.monotonic() * 1000))
        result = self.landmarker.detect_for_video(image, self.last_ts)
        return mediapipe_to_openpose67(result, w, h)

    def _tick_student(self):
        if self._source_ready():
            frame = self._read_student_frame()
            if frame is None and self.phase == "recording":
                self.finish_recording()
            elif frame is not None:
                # 1) 先用「原始未翻轉」畫面偵測，關鍵點左右才會與 OpenPose 老師骨架同側
                pts, lv, rv, ok = self._detect(frame)
                if ok:
                    draw_skeleton(frame, pts, lv, rv)
                if self.phase == "recording":
                    self.rec.append((pts, lv, rv, ok))
                if self.cam is not None:
                    # 2) 偵測與骨架繪製都完成後，才水平翻轉給使用者看 (鏡像僅用於顯示)
                    frame = cv2.flip(frame, 1)
                self._overlay(frame)
                img = to_ctk_image(cv2.cvtColor(fit_to_panel(frame), cv2.COLOR_BGR2RGB))
                self.student_label.configure(image=img, text="")
                self.student_label.image = img
                self._check_state()
        self.after(10, self._tick_student)

    def _overlay(self, frame):
        h, w = frame.shape[:2]
        if self.phase == "countdown":
            n = max(1, int(np.ceil(self.countdown_end - time.monotonic())))
            cv2.putText(frame, str(n), (w // 2 - 40, h // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 10)
        elif self.phase == "recording":
            cv2.putText(frame, "REC", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

    def _check_state(self):
        now = time.monotonic()
        if self.phase == "countdown" and now >= self.countdown_end:
            self.phase = "recording"
            self.rec = []
            self.record_start = now
            self.sim_frames_read = 0
            if self.sim_cap is not None:
                self.sim_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.player.pos = 0.0
            self.player.playing = True
            self.player.last = None
            self.player.shown = -1
            self.status_label.configure(text="錄製中，請跟著老師比劃！")
        elif self.phase == "recording":
            if self.cam is not None:
                elapsed = now - self.record_start
            else:
                elapsed = self.sim_frames_read / self.sim_fps
            if elapsed >= self.player.duration:
                self.finish_recording()

    # ---------- 練習流程 ----------
    def start_practice(self):
        if self.phase != "idle":
            return
        if not self._source_ready() and not self.cam_tried:
            self.status_label.configure(text="正在開啟攝影機…")
            self.update_idletasks()
            self._open_camera()
        if not self._source_ready():
            self.status_label.configure(text="沒有可用的畫面來源，請載入影片檔模擬")
            return
        self.reset_result()
        self.set_step(2)
        # 錄製以 1.0x、完整影片進行，倒數期間老師停在第 1 幀；結束後還原使用者的切段設定
        self.saved_slice = (self.slice_menu.get(), self.custom_entry.get())
        self.speed_btn.set("1.0x")
        self.player.speed = 1.0
        self.slice_menu.set(SLICE_MODES[0])
        self._rebuild_slices()
        self.player.set_range(1, self.player.total)
        self.player.pos = 0.0
        self.player.playing = False
        self.player.shown = -1
        self.play_btn.configure(text="⏸ 暫停")
        self._update_range_label("完整影片")
        self.phase = "countdown"
        self.countdown_end = time.monotonic() + COUNTDOWN_SECONDS
        self._set_buttons(False)
        self.status_label.configure(text="準備…")

    def _set_buttons(self, enabled):
        st = "normal" if enabled else "disabled"
        for b in (self.start_btn, self.prev_btn, self.play_btn, self.next_btn, self.replay_btn):
            b.configure(state=st)

    def finish_recording(self):
        self.phase = "idle"
        rec, self.rec = self.rec, []
        self._set_buttons(True)
        self.player.playing = True
        self.player.last = None
        self.status_label.configure(text="")
        self._restore_slice_mode()
        if len(rec) < 10:
            self._fail("錄到的畫面太少，請再試一次")
            return
        frames = np.array([r[0] for r in rec])
        student_seq, s_left, s_right = normalize_sequence(
            frames, [r[1] for r in rec], [r[2] for r in rec])
        if len(student_seq) < 10:
            self._fail("沒有偵測到上半身，請再試一次")
            return
        result = evaluate(self.teacher_seq, student_seq, self.teacher_left, self.teacher_right,
                          s_left, s_right, teacher_frames=self.player.total)
        self.last_result = result
        self._save_progress(result["score"])
        self.show_diagnostics(result)
        self.refresh_sidebar()
        self.set_step(3)
        try:
            self.main._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def _restore_slice_mode(self):
        mode, custom = getattr(self, "saved_slice", (SLICE_MODES[0], "50"))
        self.custom_entry.delete(0, "end")
        self.custom_entry.insert(0, custom)
        self.slice_menu.set(mode)
        self._rebuild_slices()

    def _fail(self, text):
        self._restore_slice_mode()
        self.set_step(1)
        self.grade_label.configure(text=text)
        self.retry_btn.configure(state="normal")

    # ---------- 診斷面板 ----------
    def reset_result(self):
        self.last_result = None
        self.score_label.configure(text="--", text_color=("gray10", "gray90"))
        self.grade_label.configure(text="完成比劃後會顯示診斷")
        self.best_label.configure(text="")
        self.tips_label.configure(text="")
        for bar, val in self.metric_bars.values():
            bar.set(0)
            bar.configure(progress_color=("#3b8ed0", "#1f6aa5"))
            val.configure(text="--")
        self.review_btn.configure(state="disabled")
        self.retry_btn.configure(state="disabled")

    def show_diagnostics(self, result):
        score = result["score"]
        diag = result["diagnostics"]
        self.score_label.configure(text=f"{score:.1f}", text_color=score_color(score))
        text = grade(score)
        if result["message"]:
            text += "\n" + result["message"]
        self.grade_label.configure(text=text)
        best = self.progress.best(self.clip_id)
        mark = "　✅ 已通關" if best >= PASS_SCORE else ""
        self.best_label.configure(text=f"歷史最高 {best:.1f}{mark}")

        for key, (bar, val) in self.metric_bars.items():
            v = diag["metrics"].get(key)
            if v is None:
                bar.set(0)
                val.configure(text="老師未使用")
            else:
                bar.set(v / 100.0)
                bar.configure(progress_color=score_color(v))
                val.configure(text=f"{v:.0f}")

        tips = list(diag["suggestions"])
        w = diag["worst_segment"]
        if w["frame_start"] is not None:
            # 對應到目前的切段；完整播放時以「切 3 段」為例
            full = self.slice_menu.get().startswith("完整")
            slices = slice_ranges(self.player.total, "切 3 段") if full else self.slices
            best_k, best_ov = None, 0
            for k, (a, b) in enumerate(slices):
                ov = min(b, w["frame_end"]) - max(a, w["frame_start"]) + 1
                if ov > best_ov:
                    best_k, best_ov = k, ov
            if best_k is not None:
                tag = f"（切 3 段時對應「片段 {best_k + 1}」）" if full else f"（對應目前的「片段 {best_k + 1}」）"
                tips = [t + tag if "偏差最大" in t else t for t in tips]
        self.tips_label.configure(text="改善建議\n" + "\n".join(f"●{t}" for t in tips))
        self.review_btn.configure(state="normal" if w["frame_start"] is not None else "disabled")
        self.retry_btn.configure(state="normal")

    def review_worst(self):
        """把老師影片切到失分最多的幀區間，降速為 0.5x 循環播放。"""
        if self.phase != "idle" or self.last_result is None:
            return
        w = self.last_result["diagnostics"]["worst_segment"]
        if w["frame_start"] is None:
            return
        self.slice_menu.set(SLICE_MODES[0])
        self._rebuild_slices()
        self.player.set_range(w["frame_start"], w["frame_end"])
        self.player.pos = float(w["frame_start"] - 1)
        self.player.playing = True
        self.player.speed = 0.5
        self.speed_btn.set("0.5x")
        self.play_btn.configure(text="⏸ 暫停")
        self._update_range_label(f"失分片段（動作{w['name']}）")
        try:
            self.main._parent_canvas.yview_moveto(0.0)
        except Exception:
            pass

    # ---------- 結束 ----------
    def on_close(self):
        for cap in (self.cam, self.sim_cap):
            if cap is not None:
                cap.release()
        try:
            self.landmarker.close()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
