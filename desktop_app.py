import os
import time
import urllib.request
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageTk

from load_how2sign_skeleton import (
    load_sentence_clips,
    load_clip_keypoints,
    DEFAULT_CSV,
    DEFAULT_BASE_DIR,
)
from normalization import normalize_sequence
from test_pipeline import evaluate

VIDEO_DIR = "val_rgb_front"
MODEL_PATH = os.path.join("models", "holistic_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
             "holistic_landmarker/float16/latest/holistic_landmarker.task")

PANEL_W, PANEL_H = 480, 360
COUNTDOWN_SECONDS = 3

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


def video_duration(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if frames > 0 else 0.0


def fit_to_panel(frame):
    h, w = frame.shape[:2]
    s = min(PANEL_W / w, PANEL_H / h)
    return cv2.resize(frame, (int(w * s), int(h * s)))


def to_photo(frame_bgr):
    rgb = cv2.cvtColor(fit_to_panel(frame_bgr), cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


def grade(score):
    if score >= 85:
        return "太棒了！"
    if score >= 70:
        return "不錯喔"
    if score >= 50:
        return "再加油"
    return "多練習幾次"


# --------------------------------------------------
# 主視窗
# --------------------------------------------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("手語互動練習")

        self.clips = list_available_clips()
        if not self.clips:
            messagebox.showerror("錯誤", "找不到同時存在於 CSV、骨架與影片資料夾的句子。")
            root.destroy()
            return
        self.landmarker = create_landmarker()
        self.last_ts = 0
        self.frame_size = (0, 0)

        self.teacher_cap = None
        self.teacher_fps = 30.0
        self.teacher_duration = 0.0
        self.teacher_seq = None
        self.teacher_left = None
        self.teacher_right = None
        self.clip_id = None

        self.cam = None          # 攝影機
        self.sim_cap = None      # 備援：影片檔模擬
        self.sim_first_frame = None
        self.sim_frames_read = 0
        self.sim_fps = 30.0

        self.state = "idle"      # idle / countdown / recording
        self.countdown_end = 0.0
        self.record_start = 0.0
        self.rec = []            # (pts, lv, rv, pose_ok)
        self.rec_size = (1, 1)

        self._build_ui()
        self._open_camera()
        self.select_clip(0)
        self._tick_teacher()
        self._tick_student()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- UI ----------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="句子：").pack(side="left")
        self.combo = ttk.Combobox(top, state="readonly", width=70,
                                  values=[f"{s[:80]}  [{c}]" for s, c in self.clips])
        self.combo.current(0)
        self.combo.pack(side="left", padx=4)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.select_clip(self.combo.current()))
        self.duration_var = tk.StringVar()
        ttk.Label(top, textvariable=self.duration_var).pack(side="left", padx=8)

        self.sentence_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.sentence_var, wraplength=2 * PANEL_W,
                  font=("Arial", 13, "bold"), padding=6).pack(fill="x")

        mid = ttk.Frame(self.root, padding=6)
        mid.pack()
        left = ttk.LabelFrame(mid, text="老師示範", padding=4)
        left.grid(row=0, column=0, padx=6)
        right = ttk.LabelFrame(mid, text="學生練習", padding=4)
        right.grid(row=0, column=1, padx=6)

        self.teacher_label = tk.Label(left, width=PANEL_W, height=PANEL_H, bg="black")
        self.teacher_label.config(width=PANEL_W // 8, height=PANEL_H // 16)
        self.teacher_label.pack()
        ttk.Button(left, text="重播示範", command=self.replay_teacher).pack(pady=4)

        self.student_label = tk.Label(right, bg="black", fg="white", font=("Arial", 14),
                                      width=PANEL_W // 8, height=PANEL_H // 16)
        self.student_label.pack()
        btns = ttk.Frame(right)
        btns.pack(pady=4)
        self.start_btn = ttk.Button(btns, text="開始比劃（3秒倒數）", command=self.start_countdown)
        self.start_btn.pack(side="left", padx=4)
        self.sim_btn = ttk.Button(btns, text="載入影片檔模擬比劃", command=self.load_sim_video)
        self.sim_btn.pack(side="left", padx=4)

        bottom = ttk.LabelFrame(self.root, text="評分", padding=8)
        bottom.pack(fill="x", padx=8, pady=6)
        self.score_var = tk.StringVar(value="--")
        self.grade_var = tk.StringVar(value="完成比劃後會顯示分數")
        ttk.Label(bottom, textvariable=self.score_var, font=("Arial", 48, "bold")).pack(side="left", padx=20)
        ttk.Label(bottom, textvariable=self.grade_var, font=("Arial", 20)).pack(side="left", padx=20)
        self.retry_btn = ttk.Button(bottom, text="再試一次", command=self.retry, state="disabled")
        self.retry_btn.pack(side="right", padx=10)

    # ---------- 攝影機 ----------
    def _open_camera(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened() and cap.read()[0]:
            self.cam = cap
            self.sim_btn.pack_forget()
        else:
            if cap is not None:
                cap.release()
            self.cam = None
            self.start_btn.config(state="disabled")
            self.student_label.config(
                text="未偵測到攝影機\n請按「載入影片檔模擬比劃」", image="")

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
        self.start_btn.config(state="normal")

    def _source_ready(self):
        return self.cam is not None or self.sim_cap is not None

    # ---------- 句子 / 老師 ----------
    def select_clip(self, idx):
        sentence, clip_id = self.clips[idx]
        self.clip_id = clip_id
        path = os.path.join(VIDEO_DIR, clip_id + ".mp4")
        self.sentence_var.set(sentence)
        self.teacher_duration = video_duration(path)
        self.duration_var.set(f"影片長度：{self.teacher_duration:.1f} 秒")
        if self.teacher_cap is not None:
            self.teacher_cap.release()
        self.teacher_cap = cv2.VideoCapture(path)
        self.teacher_fps = self.teacher_cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.teacher_seq, self.teacher_left, self.teacher_right = load_clip_keypoints(
            os.path.join(DEFAULT_BASE_DIR, clip_id))
        self.reset_result()
        self.cancel_recording()

    def replay_teacher(self):
        if self.teacher_cap is not None:
            self.teacher_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _tick_teacher(self):
        if self.teacher_cap is not None:
            ok, frame = self.teacher_cap.read()
            if not ok:
                self.teacher_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.teacher_cap.read()
            if ok:
                self._teacher_photo = to_photo(frame)
                self.teacher_label.config(image=self._teacher_photo, width=0, height=0)
        self.root.after(int(1000 / self.teacher_fps), self._tick_teacher)

    # ---------- 學生 ----------
    def _read_student_frame(self):
        """回傳 BGR 畫面或 None (影片檔模擬時 EOF)。"""
        if self.cam is not None:
            ok, frame = self.cam.read()
            return frame if ok else None
        if self.sim_cap is not None:
            if self.state == "countdown":
                return self.sim_first_frame.copy()
            ok, frame = self.sim_cap.read()
            if ok:
                self.sim_frames_read += 1
                return frame
            if self.state == "recording":
                return None
            self.sim_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.sim_cap.read()
            return frame if ok else None
        return None

    def reset_landmarker(self):
        """畫面來源或解析度改變時，重建偵測器 (MediaPipe 串流中途換解析度會出錯)。"""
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
            if frame is None and self.state == "recording":
                self.finish_recording()
            elif frame is not None:
                # 1) 先用「原始未翻轉」畫面偵測，關鍵點左右才會與 OpenPose 老師骨架同側
                pts, lv, rv, ok = self._detect(frame)
                if ok:
                    draw_skeleton(frame, pts, lv, rv)
                if self.state == "recording":
                    self.rec.append((pts, lv, rv, ok))
                    self.rec_size = frame.shape[:2]
                if self.cam is not None:
                    # 2) 偵測與骨架繪製都完成後，才水平翻轉給使用者看 (鏡像僅用於顯示)
                    frame = cv2.flip(frame, 1)
                self._overlay(frame)
                self._student_photo = to_photo(frame)
                self.student_label.config(image=self._student_photo, text="", width=0, height=0)
                self._check_state()
        self.root.after(10, self._tick_student)

    def _overlay(self, frame):
        h, w = frame.shape[:2]
        if self.state == "countdown":
            n = max(1, int(np.ceil(self.countdown_end - time.monotonic())))
            cv2.putText(frame, str(n), (w // 2 - 40, h // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 10)
        elif self.state == "recording":
            cv2.putText(frame, "REC", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

    def _check_state(self):
        now = time.monotonic()
        if self.state == "countdown" and now >= self.countdown_end:
            self.state = "recording"
            self.rec = []
            self.record_start = now
            self.sim_frames_read = 0
            if self.sim_cap is not None:
                self.sim_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.replay_teacher()
        elif self.state == "recording":
            if self.cam is not None:
                elapsed = now - self.record_start
            else:
                elapsed = self.sim_frames_read / self.sim_fps
            if elapsed >= self.teacher_duration:
                self.finish_recording()

    # ---------- 流程 ----------
    def start_countdown(self):
        if not self._source_ready() or self.state != "idle":
            return
        self.reset_result()
        self.state = "countdown"
        self.countdown_end = time.monotonic() + COUNTDOWN_SECONDS
        self.start_btn.config(state="disabled")
        self.grade_var.set("準備…")

    def cancel_recording(self):
        self.state = "idle"
        self.rec = []
        if self._source_ready():
            self.start_btn.config(state="normal")

    def finish_recording(self):
        self.state = "idle"
        rec, self.rec = self.rec, []
        if self._source_ready():
            self.start_btn.config(state="normal")
        if len(rec) < 10:
            self.grade_var.set("錄到的畫面太少，請再試一次")
            self.retry_btn.config(state="normal")
            return
        frames = np.array([r[0] for r in rec])
        student_seq, s_left, s_right = normalize_sequence(
            frames, [r[1] for r in rec], [r[2] for r in rec])
        if len(student_seq) < 10:
            self.grade_var.set("沒有偵測到上半身，請再試一次")
            self.retry_btn.config(state="normal")
            return
        result = evaluate(self.teacher_seq, student_seq, self.teacher_left,
                          self.teacher_right, s_left, s_right)
        score = result["score"]
        self.score_var.set(f"{score:.1f}")
        self.grade_var.set(f"{grade(score)}  {result['message']}".strip())
        self.retry_btn.config(state="normal")

    def reset_result(self):
        self.score_var.set("--")
        self.grade_var.set("完成比劃後會顯示分數")
        self.retry_btn.config(state="disabled")

    def retry(self):
        self.reset_result()
        self.start_countdown()

    def on_close(self):
        for cap in (self.cam, self.sim_cap, self.teacher_cap):
            if cap is not None:
                cap.release()
        self.landmarker.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
