import os
import glob
import json
import numpy as np

def load_clip_keypoints(clip_folder_path):
    """
    讀取指定 clip 資料夾下所有 OpenPose JSON 檔，並組合為時序矩陣
    """
    json_files = sorted(glob.glob(os.path.join(clip_folder_path, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"在 {clip_folder_path} 找不到 JSON 檔案")

    sequence_keypoints = []

    for file_path in json_files:
        with open(file_path, "r") as f:
            data = json.load(f)

        if not data.get("people"):
            continue
        
        person = data["people"][0]
        
        # 提取人體 (25點) 與雙手 (各21點) 座標
        pose = np.array(person["pose_keypoints_2d"]).reshape(-1, 3)[:, :2]
        hand_left = np.array(person["hand_left_keypoints_2d"]).reshape(-1, 3)[:, :2]
        hand_right = np.array(person["hand_right_keypoints_2d"]).reshape(-1, 3)[:, :2]
        
        # 拼接全身關鍵點 (可依需求調整組合)
        frame_keypoints = np.vstack([pose, hand_left, hand_right])
        sequence_keypoints.append(frame_keypoints)

    return np.array(sequence_keypoints) # Shape: (Frames, Total_Joints, 2)