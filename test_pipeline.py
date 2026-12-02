import os
import numpy as np
from scipy.spatial.distance import cdist

from load_how2sign_skeleton import (
    load_sentence_clips,
    load_clip_keypoints,
    DEFAULT_CSV,
    DEFAULT_BASE_DIR,
)

# --------------------------------------------------
# 評分參數
# --------------------------------------------------
BODY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 18]
LEFT_HAND = list(range(25, 46))
RIGHT_HAND = list(range(46, 67))
SELECTED = BODY_INDICES + LEFT_HAND + RIGHT_HAND

N_RESAMPLE = 64          # 兩段序列都依時間比例重取樣成相同幀數
BAND_RATIO = 0.2         # DTW 視窗半徑 = 0.2 * 序列長度 (Sakoe-Chiba band)
VEL_WEIGHT = 2.0         # 速度向量 (dx, dy) 在距離中的權重
MISS_PENALTY = 6.0       # 老師該幀有手、學生該幀沒偵測到：每隻手的固定懲罰距離
EXTRA_HAND_PENALTY = 2.5  # 老師該幀沒有手、學生卻有手在鏡頭內：每隻手的固定懲罰距離
DECAY_K = 0.15           # score = 100 * exp(-K * max(0, avg_dist - DIST_FLOOR))
DIST_FLOOR = 2.0         # MediaPipe 與 OpenPose 之間無法避免的基準誤差

MIN_HAND_RATIO = 0.30    # 學生有偵測到手的幀數比例低於此值 (且老師有比劃) -> 封頂
TEACHER_HAND_RATIO = 0.30
NO_HAND_CAP = 12.0
STATIC_STD = 0.10        # 學生雙手位置的時間標準差 (肩寬為單位) 低於此值視為靜止
STATIC_DISP = 0.03       # 學生雙手平均幀間位移 (取樣 N_RESAMPLE 幀) 低於此值視為靜止
STATIC_CAP = 10.0

# 實測：老師影片 (MediaPipe 處理後) 雙手位置標準差 0.18~0.40、平均幀間位移 0.06~0.20；隨機亂晃位移約 1.3。
JITTER_DISP = 0.45       # 平均幀間位移超過此值視為亂晃
JITTER_CAP = 20.0

MSG_NO_HANDS = "未偵測到手部，請將雙手舉入鏡頭內"
MSG_STATIC = "幾乎沒有動作，請跟著老師比劃"
MSG_JITTER = "動作過於雜亂，請放慢並跟著老師比劃"


# --------------------------------------------------
# 前處理
# --------------------------------------------------
def _resample(seq, lv, rv, n=N_RESAMPLE):
    """依時間比例線性內插成 n 幀；遮罩取最近幀。"""
    t = len(seq)
    pos = np.linspace(0, t - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    f = (pos - lo)[:, None, None]
    out = seq[lo] * (1 - f) + seq[hi] * f
    near = np.rint(pos).astype(int)
    return out, lv[near], rv[near]


def _hand_motion(seq, valid, idx):
    """回傳 (位置標準差, 平均幀間位移)，只用實際偵測到的幀。"""
    if valid.sum() < 3:
        return 0.0, 0.0
    pts = seq[valid][:, idx, :]
    std = float(pts.std(axis=0).mean())
    disp = float(np.linalg.norm(np.diff(pts, axis=0), axis=2).mean())
    return std, disp


def _dtw_band(cost, radius):
    """帶狀 DTW (|i-j| <= radius)。回傳 (累積成本, 路徑長度)。"""
    n, m = cost.shape
    acc = np.full((n, m), np.inf)
    steps = np.zeros((n, m))
    acc[0, 0] = cost[0, 0]
    steps[0, 0] = 1
    for i in range(n):
        j0 = max(0, i - radius)
        j1 = min(m, i + radius + 1)
        for j in range(j0, j1):
            if i == 0 and j == 0:
                continue
            best, bs = np.inf, 0
            for pi, pj in ((i - 1, j), (i, j - 1), (i - 1, j - 1)):
                if pi >= 0 and pj >= 0 and acc[pi, pj] < best:
                    best, bs = acc[pi, pj], steps[pi, pj]
            acc[i, j] = best + cost[i, j]
            steps[i, j] = bs + 1
    return acc[-1, -1], steps[-1, -1]


def _features(seq):
    """回傳 {部位: (座標, 速度)}。速度由 3 幀平滑後的座標求導，降低偵測抖動的影響。"""
    out = {}
    for name, idx in (("body", BODY_INDICES), ("left", LEFT_HAND), ("right", RIGHT_HAND)):
        pos = seq[:, idx, :].reshape(len(seq), -1)
        padded = np.pad(pos, ((1, 1), (0, 0)), mode="edge")
        smooth = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
        out[name] = (pos, np.gradient(smooth, axis=0))
    return out


# --------------------------------------------------
# 評分
# --------------------------------------------------
def evaluate(teacher, student, t_left=None, t_right=None, s_left=None, s_right=None):
    """
    teacher, student: (T, 67, 2) 已正規化序列。
    *_left / *_right: (T,) bool，該幀手部是否「實際偵測到」(未提供則視為全部偵測到)。
    回傳 dict: score, message, reason ('ok' / 'no_hands' / 'static' / 'jitter'), avg_dist
    """
    def mask(m, n):
        return np.ones(n, dtype=bool) if m is None else np.asarray(m, dtype=bool)

    t_left, t_right = mask(t_left, len(teacher)), mask(t_right, len(teacher))
    s_left, s_right = mask(s_left, len(student)), mask(s_right, len(student))

    # 手部偵測比例 (任一手有偵測到即算)
    teacher_ratio = float((t_left | t_right).mean())
    student_ratio = float((s_left | s_right).mean())

    t, tl, tr = _resample(np.asarray(teacher, dtype=np.float32), t_left, t_right)
    s, sl, sr = _resample(np.asarray(student, dtype=np.float32), s_left, s_right)

    # 距離矩陣 = 座標距離 + 速度向量距離，手部依遮罩處理：
    #   師生該幀手部都實際偵測到 -> 計算座標與速度距離
    #   老師有、學生沒偵測到     -> 固定懲罰 MISS_PENALTY (不使用補齊座標)
    #   老師該幀沒有手、學生有   -> 固定懲罰 EXTRA_HAND_PENALTY
    #   兩邊都沒有               -> 不比較
    ft, fs = _features(t), _features(s)
    cost = (cdist(ft["body"][0], fs["body"][0])
            + VEL_WEIGHT * cdist(ft["body"][1], fs["body"][1]))
    for name, tm, sm in (("left", tl, sl), ("right", tr, sr)):
        both = tm[:, None] & sm[None, :]
        hand = cdist(ft[name][0], fs[name][0]) + VEL_WEIGHT * cdist(ft[name][1], fs[name][1])
        cost += np.where(both, hand, 0.0)
        cost += MISS_PENALTY * (tm[:, None] & ~sm[None, :])
        cost += EXTRA_HAND_PENALTY * (~tm[:, None] & sm[None, :])
    radius = max(1, int(round(BAND_RATIO * N_RESAMPLE)))
    total, length = _dtw_band(cost, radius)
    avg_dist = float(total / length)
    score = 100.0 * np.exp(-DECAY_K * max(0.0, avg_dist - DIST_FLOOR))

    reason, message = "ok", ""
    if teacher_ratio >= TEACHER_HAND_RATIO and student_ratio < MIN_HAND_RATIO:
        score = min(score, NO_HAND_CAP)
        reason, message = "no_hands", MSG_NO_HANDS
    else:
        lstd, ldisp = _hand_motion(s, sl, LEFT_HAND)
        rstd, rdisp = _hand_motion(s, sr, RIGHT_HAND)
        if max(lstd, rstd) < STATIC_STD or max(ldisp, rdisp) < STATIC_DISP:
            score = min(score, STATIC_CAP)
            reason, message = "static", MSG_STATIC
        elif max(ldisp, rdisp) > JITTER_DISP:
            score = min(score, JITTER_CAP)
            reason, message = "jitter", MSG_JITTER

    return {"score": round(float(max(0.0, score)), 1), "message": message,
            "reason": reason, "avg_dist": round(avg_dist, 3)}


def calculate_score(seq1, seq2, mask1=None, mask2=None):
    """
    seq1: 老師序列, seq2: 學生序列。
    mask1 / mask2: (left_valid, right_valid) 二元組，可省略。
    """
    m1 = mask1 or (None, None)
    m2 = mask2 or (None, None)
    return evaluate(seq1, seq2, m1[0], m1[1], m2[0], m2[1])["score"]


if __name__ == "__main__":
    if not os.path.exists(DEFAULT_CSV):
        print(f"錯誤：找不到 {DEFAULT_CSV}")
        raise SystemExit(1)
    if not os.path.exists(DEFAULT_BASE_DIR):
        print(f"錯誤：找不到資料夾 '{DEFAULT_BASE_DIR}'")
        raise SystemExit(1)

    clips = load_sentence_clips(DEFAULT_CSV, DEFAULT_BASE_DIR)
    if not clips:
        print(f"錯誤：CSV 中沒有任何 Clip 存在於 '{DEFAULT_BASE_DIR}'")
        raise SystemExit(1)

    sentence, clip_id = clips[0]
    print(f"本機可用 Clip 數: {len(clips)}")
    print("=== 找到可用的測試教材 ===")
    print(f"測試句子: '{sentence}'")
    print(f"對應 Clip ID: {clip_id}")

    t_seq, t_lv, t_rv = load_clip_keypoints(os.path.join(DEFAULT_BASE_DIR, clip_id))
    print(f"讀取骨架: 總幀數 {t_seq.shape[0]}, 關節點 {t_seq.shape[1]}")

    # 模擬學員比對 (加入雜訊)
    s_seq = t_seq + np.random.normal(0, 0.05, t_seq.shape)
    result = evaluate(t_seq, s_seq, t_lv, t_rv, t_lv, t_rv)
    print("\n--- 模擬比對結果 ---")
    print(f"最終得分: {result['score']} 分 {result['message']}")
