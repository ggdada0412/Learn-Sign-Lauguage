import os
import re
import glob
import json
import numpy as np
import pandas as pd

from normalization import normalize_sequence, POSE_N, HAND_N

DEFAULT_CSV = "how2sign_realigned_val.csv"
DEFAULT_BASE_DIR = os.path.join("val_2D_keypoints", "openpose_output", "json")

# OpenPose 即使沒看到手也會輸出座標 (信心值很低)。整隻手平均信心低於此值視為缺失。
# 資料中信心值呈兩群 (約 0.04 與 0.3 以上)，0.15 落在空隙中。
HAND_CONF_MIN = 0.15


def load_sentence_clips(csv_path=DEFAULT_CSV, base_dir=DEFAULT_BASE_DIR):
    """
    從 How2Sign CSV (Tab 分隔) 讀取 (句子, Clip ID)，
    只保留 base_dir 中本機實際存在的資料夾。
    Clip ID = SENTENCE_NAME，句子 = SENTENCE。
    """
    df = pd.read_csv(csv_path, sep="\t")
    local_clips = {d for d in os.listdir(base_dir)
                   if os.path.isdir(os.path.join(base_dir, d))}
    df = df[df["SENTENCE_NAME"].isin(local_clips)]
    return list(zip(df["SENTENCE"], df["SENTENCE_NAME"]))


def _read_hand(person, key):
    """回傳 (21, 2) 座標與是否有效。長度不對、全為 0 或平均信心過低視為缺失。"""
    raw = person.get(key, [])
    if len(raw) != HAND_N * 3:
        return np.zeros((HAND_N, 2)), False
    full = np.array(raw, dtype=np.float32).reshape(-1, 3)
    arr = full[:, :2]
    if not np.any(arr) or full[:, 2].mean() < HAND_CONF_MIN:
        return arr, False
    return arr, True


def _frame_number(path, fallback):
    """從檔名 (..._000000000187_keypoints.json) 取出原始影片的幀編號。"""
    m = re.search(r"_(\d+)_keypoints\.json$", os.path.basename(path))
    return int(m.group(1)) if m else fallback


def load_clip_keypoints(clip_folder_path, return_indices=False):
    """
    讀取一個 clip 資料夾內所有 OpenPose JSON，回傳已正規化的
    (seq, left_valid, right_valid)。seq 為 (Frames, 67, 2)
    (身體 25 + 左手 21 + 右手 21)，遮罩為 (Frames,) bool。
    return_indices=True 時多回傳第 4 個值：每幀對應的原始影片幀編號 (OpenPose 每隔一幀輸出一次)。
    """
    json_files = sorted(glob.glob(os.path.join(clip_folder_path, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"在 {clip_folder_path} 找不到 JSON 檔")

    frames, left_valid, right_valid, numbers = [], [], [], []
    for n, file_path in enumerate(json_files):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not data.get("people"):
            continue
        person = data["people"][0]

        pose = np.array(person["pose_keypoints_2d"], dtype=np.float32).reshape(-1, 3)[:POSE_N, :2]
        lh, lv = _read_hand(person, "hand_left_keypoints_2d")
        rh, rv = _read_hand(person, "hand_right_keypoints_2d")

        numbers.append(_frame_number(file_path, n * 2))
        frames.append(np.vstack([pose, lh, rh]))
        left_valid.append(lv)
        right_valid.append(rv)

    if not frames:
        raise ValueError(f"{clip_folder_path} 中沒有偵測到人物")
    seq, lv, rv, kept = normalize_sequence(np.array(frames), left_valid, right_valid,
                                           return_kept=True)
    if return_indices:
        return seq, lv, rv, np.array(numbers)[kept]
    return seq, lv, rv
