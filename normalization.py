import numpy as np

def normalize_keypoints(keypoints):
    """
    keypoints: shape (N, 2) 的座標陣列, 例如 N 個 [x, y]
    """
    # 假設索引 2, 5 是左右肩 (依 OpenPose / MediaPipe 格式調整)
    left_shoulder = keypoints[2]
    right_shoulder = keypoints[5]
    
    # 1. 計算肩中心點並平移至 (0,0)
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    normalized = keypoints - shoulder_center
    
    # 2. 計算雙肩距離作為縮放比例
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_dist > 0:
        normalized = normalized / shoulder_dist
        
    return normalized