import numpy as np

POSE_N = 25
HAND_N = 21
LEFT_HAND = slice(POSE_N, POSE_N + HAND_N)
RIGHT_HAND = slice(POSE_N + HAND_N, POSE_N + 2 * HAND_N)


def normalize_keypoints(keypoints):
    """
    keypoints: shape (N, 2)，N 個 [x, y]。
    以肩膀中心 (索引 2, 5) 為原點，並以肩寬縮放。
    若肩膀無效 (肩寬為 0) 則回傳 None。
    """
    keypoints = np.asarray(keypoints, dtype=np.float32)
    left_shoulder = keypoints[2]
    right_shoulder = keypoints[5]
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_dist <= 0:
        return None
    center = (left_shoulder + right_shoulder) / 2.0
    return (keypoints - center) / shoulder_dist


def normalize_sequence(frames, left_valid, right_valid, return_kept=False):
    """
    frames: (T, 67, 2) 原始座標 (缺失的手部內容會被忽略)
    left_valid / right_valid: (T,) bool，該幀手部是否偵測到
    流程: 先正規化 (手部缺失不影響結果)，再把缺失的手部
    設為前一幀的手部座標，若沒有前一幀則設為 (0, 0)。
    肩膀無效的幀會被丟棄。
    回傳 (seq, left_valid, right_valid)，遮罩與 seq 逐幀對齊，
    供評分時區分「真的偵測到」與「補出來的」手部。
    return_kept=True 時多回傳第 4 個值：每個輸入幀是否被保留 (bool 陣列)。
    """
    out, out_lv, out_rv, kept = [], [], [], []
    prev_left = np.zeros((HAND_N, 2), dtype=np.float32)
    prev_right = np.zeros((HAND_N, 2), dtype=np.float32)
    for kp, lv, rv in zip(frames, left_valid, right_valid):
        norm = normalize_keypoints(kp)
        kept.append(norm is not None)
        if norm is None:
            continue
        if lv:
            prev_left = norm[LEFT_HAND].copy()
        else:
            norm[LEFT_HAND] = prev_left
        if rv:
            prev_right = norm[RIGHT_HAND].copy()
        else:
            norm[RIGHT_HAND] = prev_right
        out.append(norm)
        out_lv.append(bool(lv))
        out_rv.append(bool(rv))
    result = (np.array(out, dtype=np.float32),
              np.array(out_lv, dtype=bool),
              np.array(out_rv, dtype=bool))
    return result + (np.array(kept, dtype=bool),) if return_kept else result
