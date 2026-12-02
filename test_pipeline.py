import os
import glob
import json
import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

# --------------------------------------------------
# 1. 座標正規化 (Normalization)
# --------------------------------------------------
def normalize_keypoints(keypoints):
    """將骨架座標平移至肩膀中心，並依雙肩距離縮放"""
    keypoints = np.array(keypoints, dtype=np.float32)
    if len(keypoints) < 8:
        return keypoints
    
    left_shoulder = keypoints[2]
    right_shoulder = keypoints[5]
    
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    normalized = keypoints - shoulder_center
    
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_dist > 0:
        normalized = normalized / shoulder_dist
        
    return normalized

# --------------------------------------------------
# 2. 讀取 How2Sign 的 2D 骨架 JSON 序列
# --------------------------------------------------
def load_clip_keypoints(clip_folder_path):
    """讀取 How2Sign JSON，包含身體 (25點) 與 雙手手指 (左21點 + 右21點 = 共67點)"""
    json_files = sorted(glob.glob(os.path.join(clip_folder_path, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"在路徑 {clip_folder_path} 下找不到 JSON 骨架檔")

    sequence_keypoints = []
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not data.get("people"):
            continue
        
        person = data["people"][0]
        # 1. 身體 25 點
        pose = np.array(person.get("pose_keypoints_2d", [])).reshape(-1, 3)[:, :2]
        
        # 2. 左手 21 點 (不存在則補 0)
        lh_raw = person.get("hand_left_keypoints_2d", [])
        lh = np.array(lh_raw).reshape(-1, 3)[:, :2] if len(lh_raw) == 63 else np.zeros((21, 2))
        
        # 3. 右手 21 點 (不存在則補 0)
        rh_raw = person.get("hand_right_keypoints_2d", [])
        rh = np.array(rh_raw).reshape(-1, 3)[:, :2] if len(rh_raw) == 63 else np.zeros((21, 2))
        
        # 合併為 67 點特徵矩陣
        full_pose = np.vstack([pose, lh, rh])
        
        norm_pose = normalize_keypoints(full_pose)
        sequence_keypoints.append(norm_pose)

    return np.array(sequence_keypoints)
# --------------------------------------------------
# 3. 計算 DTW 動作相似度分數
# --------------------------------------------------
def calculate_score(seq1, seq2):
    """
    計算 DTW 動作分數
    涵蓋：上半身核心 15 點 + 左手 21 指節點 (25-45) + 右手 21 指節點 (46-66)
    """
    body_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 18]
    left_hand_indices = list(range(25, 46))
    right_hand_indices = list(range(46, 67))
    
    selected_indices = body_indices + left_hand_indices + right_hand_indices
    
    s1_selected = seq1[:, selected_indices, :]
    s2_selected = seq2[:, selected_indices, :]
    
    t1_flat = s1_selected.reshape(s1_selected.shape[0], -1)
    t2_flat = s2_selected.reshape(s2_selected.shape[0], -1)
    
    distance, path = fastdtw(t1_flat, t2_flat, dist=euclidean)
    avg_dist = distance / len(path)
    
    # 關節點增加後，衰減係數微調為 -0.02 保持評分區間合理
    score = max(0, 100 * np.exp(-0.02 * avg_dist))
    return round(score, 1)

# --------------------------------------------------
# 4. 主測試程式 (自動搜尋本機現存 Clip)
# --------------------------------------------------
if __name__ == "__main__":
    index_file = "how2sign_val_index.json"
    base_dir = os.path.join("val_2D_keypoints", "openpose_output", "json")

    if not os.path.exists(index_file):
        print(f"錯誤：找不到 {index_file}，請先確認 translation.py 是否順利執行。")
        exit()

    if not os.path.exists(base_dir):
        print(f"錯誤：找不到資料夾 '{base_dir}'，請檢查目錄結構。")
        exit()

    with open(index_file, "r", encoding="utf-8") as f:
        sentence_map = json.load(f)

    # 掃描本機資料夾中真正存在的 Clip ID
    local_clips = set(os.listdir(base_dir))

    # 自動匹配第一個本機現存的 Clip
    matched_clip = None
    matched_sentence = None
    for sentence, clip_id in sentence_map.items():
        if clip_id in local_clips:
            matched_clip = clip_id
            matched_sentence = sentence
            break

    if matched_clip:
        print("=== 成功找到可用的本機測試骨架 ===")
        print(f"測試單句: '{matched_sentence}'")
        print(f"對應 Clip ID: {matched_clip}")

        clip_path = os.path.join(base_dir, matched_clip)
        teacher_seq = load_clip_keypoints(clip_path)
        print(f"成功讀取老師骨架序列！總幀數: {teacher_seq.shape[0]}, 關節點數: {teacher_seq.shape[1]}")
        
        # 模擬學生比劃 (加入微小隨機誤差進行測試)
        student_seq = teacher_seq + np.random.normal(0, 0.05, teacher_seq.shape)
        
        score = calculate_score(teacher_seq, student_seq)
        print("\n--- 模擬比對結果 ---")
        print(f"動作匹配分數: {score} 分")
    else:
        print(f"錯誤：在 '{base_dir}' 裡面找不到任何與索引檔匹配的 Clip 資料夾。")