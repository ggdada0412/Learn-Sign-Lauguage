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
    """帶狀 DTW (|i-j| <= radius)。回傳 (累積成本, 路徑長度, 對齊路徑 [(i, j), ...])。"""
    n, m = cost.shape
    acc = np.full((n, m), np.inf)
    steps = np.zeros((n, m))
    pred = {}
    acc[0, 0] = cost[0, 0]
    steps[0, 0] = 1
    for i in range(n):
        j0 = max(0, i - radius)
        j1 = min(m, i + radius + 1)
        for j in range(j0, j1):
            if i == 0 and j == 0:
                continue
            best, bs, bp = np.inf, 0, None
            for pi, pj in ((i - 1, j), (i, j - 1), (i - 1, j - 1)):
                if pi >= 0 and pj >= 0 and acc[pi, pj] < best:
                    best, bs, bp = acc[pi, pj], steps[pi, pj], (pi, pj)
            acc[i, j] = best + cost[i, j]
            steps[i, j] = bs + 1
            pred[(i, j)] = bp
    path, node = [], (n - 1, m - 1)
    while node is not None:
        path.append(node)
        node = pred.get(node)
    path.reverse()
    return acc[-1, -1], steps[-1, -1], path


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
# 診斷 (只讀取評分過程的中間結果，不影響分數)
# --------------------------------------------------
SEGMENT_NAMES = ("前段", "中段", "後段")
MIN_USED_FRAMES = 4      # 老師在對齊路徑上至少有這麼多幀用到該手，才分析該手
HAND_ERR_HIGH = 2.5      # 單手平均誤差 (座標 + 速度 + 缺失懲罰) 超過此值視為偏高
HAND_ACC_FLOOR = 1.0     # 單手準確度 = 100 * exp(-K * max(0, 誤差 - FLOOR))
HAND_ACC_K = 0.25
POS_REF = 1.0            # 座標誤差 / 速度誤差的「正常」參考值 (取同一支影片的典型值)
VEL_REF = 0.8
ISSUE_RATIO = 1.5        # 誤差超過參考值的倍數，才算該項有問題
TRAJ_K = 0.6             # 動作軌跡準確度 = 100 * exp(-K * 速度誤差倍數超出量)
RHYTHM_TOL = 3.0         # 對齊路徑平均偏移超過此幀數 (以 64 幀計) 視為搶拍或落拍


def _diagnose(score, reason, cost, path, body_pos, body_vel, parts, radius,
              teacher_frames, sl, sr):
    I = np.array([p[0] for p in path])
    J = np.array([p[1] for p in path])
    n = cost.shape[0]
    diag = {}

    # 1. 左右手個別偏差
    hands = {}
    for name, sm in (("left", sl), ("right", sr)):
        P = parts[name]
        used = int(P["tm"][I].sum()) >= MIN_USED_FRAMES
        info = {"used": used, "detect_ratio": round(float(sm.mean()), 2),
                "error": None, "accuracy": None, "high": False}
        if used:
            err = float((P["pos"][I, J] + P["vel"][I, J] + P["pen"][I, J])[P["tm"][I]].mean())
            info["error"] = round(err, 2)
            info["accuracy"] = round(float(100.0 * np.exp(-HAND_ACC_K * max(0.0, err - HAND_ACC_FLOOR))), 1)
            info["high"] = err > HAND_ERR_HIGH
        hands[name] = info
    highs = [k for k in ("left", "right") if hands[k]["high"]]
    diag["hands"] = hands
    diag["hand_summary"] = ("both_high" if len(highs) == 2 else
                            f"{highs[0]}_high" if highs else "ok")

    # 2. 姿勢位置 vs. 移動方向 (速度向量) 誤差
    pos_err = float((body_pos[I, J] + sum(parts[k]["pos"][I, J] for k in parts)).mean())
    vel_err = float((body_vel[I, J] + sum(parts[k]["vel"][I, J] for k in parts)).mean())
    pos_ratio, vel_ratio = pos_err / POS_REF, vel_err / VEL_REF
    if max(pos_ratio, vel_ratio) < ISSUE_RATIO:
        issue = "ok"
    elif pos_ratio > 1.3 * vel_ratio:
        issue = "position"
    elif vel_ratio > 1.3 * pos_ratio:
        issue = "direction"
    else:
        issue = "both"
    diag["position_error"] = round(pos_err, 3)
    diag["direction_error"] = round(vel_err, 3)
    diag["main_issue"] = issue
    trajectory = 100.0 * np.exp(-TRAJ_K * max(0.0, vel_ratio - 1.0))

    # 3. 動作節奏：對齊路徑偏移 (學生比對到老師第 i 幀的動作出現在第 j 幀；j > i 代表落拍)
    offset = float(np.mean(J - I))
    label = "slow" if offset > RHYTHM_TOL else "fast" if offset < -RHYTHM_TOL else "steady"
    rhythm = 100.0 * (1.0 - min(1.0, abs(offset) / radius))
    diag["rhythm"] = {"offset_frames": round(offset, 1), "label": label, "score": round(rhythm, 1)}

    # 4. 失分最嚴重的區段 (老師時間軸均分前/中/後)
    seg_err = []
    bounds = np.array_split(np.arange(n), 3)
    for b in bounds:
        sel = (I >= b[0]) & (I <= b[-1])
        seg_err.append(float(cost[I[sel], J[sel]].mean()) if sel.any() else 0.0)
    w = int(np.argmax(seg_err))
    worst = {"index": w, "name": SEGMENT_NAMES[w], "error": round(seg_err[w], 2),
             "start_frac": float(bounds[w][0] / n), "end_frac": float((bounds[w][-1] + 1) / n),
             "frame_start": None, "frame_end": None}
    if teacher_frames:
        worst["frame_start"] = max(1, int(round(worst["start_frac"] * teacher_frames)) + 1)
        worst["frame_end"] = min(teacher_frames, int(round(worst["end_frac"] * teacher_frames)))
    diag["segment_errors"] = [round(e, 2) for e in seg_err]
    diag["worst_segment"] = worst

    # 5. 手部偵測狀態
    diag["detection"] = {"reason": reason, "left_ratio": hands["left"]["detect_ratio"],
                         "right_ratio": hands["right"]["detect_ratio"]}

    diag["metrics"] = {"left": hands["left"]["accuracy"], "right": hands["right"]["accuracy"],
                       "trajectory": round(float(trajectory), 1), "rhythm": round(rhythm, 1)}
    diag["suggestions"] = _suggestions(score, diag)
    return diag


def _suggestions(score, diag):
    """依診斷結果產生最多 3 條繁體中文建議。"""
    out = []
    reason = diag["detection"]["reason"]
    if reason == "no_hands":
        out.append("沒有偵測到你的手：請稍微後退，讓上半身與雙手完整入鏡，並確認光線充足、背景不要太雜。")
    elif reason == "static":
        out.append("偵測到幾乎沒有動作：請跟著老師的節奏大幅度比劃，動作不要停住。")
    elif reason == "jitter":
        out.append("動作過於快速雜亂：請放慢揮動速度，快速揮動會造成影像模糊而抓不到手指。")
    if out:
        # 觸發偵測類懲罰時，分項誤差沒有參考價值，先請使用者排除問題
        out.append("請先排除上述問題再重新比劃，分數才能反映動作的準確度。")
        return out
    if score >= 90:
        return ["整體動作非常接近老師，可以進入下一課了。"]

    w = diag["worst_segment"]
    if w["frame_start"] is not None:
        out.append(f"動作{w['name']}（約第 {w['frame_start']}–{w['frame_end']} 幀）偏差最大，"
                   "建議用 0.5x 慢速重看該片段。")
    else:
        out.append(f"動作{w['name']}偏差最大，建議用 0.5x 慢速重看該片段。")

    side = {"left": "左手", "right": "右手"}
    summary = diag["hand_summary"]
    if summary == "both_high":
        out.append("雙手姿勢皆有偏差：先看清楚雙手的擺放位置與手型，再慢慢跟著做。")
    elif summary.endswith("_high"):
        out.append(f"{side[summary.split('_')[0]]}誤差偏高：特別留意{side[summary.split('_')[0]]}的位置與手型。")

    issue = diag["main_issue"]
    if issue == "position":
        out.append("主要失分在手部擺放位置或手型不夠精準，請對照老師手的高度與手指形狀。")
    elif issue == "direction":
        out.append("主要失分在移動軌跡與方向和老師不同，請觀察老師手移動的方向與路徑。")
    elif issue == "both":
        out.append("手的位置與移動方向都有偏差，建議先用慢速分段練習。")

    rh = diag["rhythm"]["label"]
    if rh == "fast":
        out.append("你的動作比老師快（搶拍），試著放慢並配合老師的節奏。")
    elif rh == "slow":
        out.append("你的動作比老師慢（落拍），可以提早一點開始比劃。")
    return out[:3]


# --------------------------------------------------
# 評分
# --------------------------------------------------
def evaluate(teacher, student, t_left=None, t_right=None, s_left=None, s_right=None,
             teacher_frames=None):
    """
    teacher, student: (T, 67, 2) 已正規化序列。
    *_left / *_right: (T,) bool，該幀手部是否「實際偵測到」(未提供則視為全部偵測到)。
    teacher_frames: 老師影片總幀數 (選填)，用來把失分區段換算成影片幀編號。
    回傳 dict: score, message, reason ('ok' / 'no_hands' / 'static' / 'jitter'), avg_dist,
    diagnostics (結構化診斷，見 _diagnose)。診斷不影響分數。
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
    body_pos = cdist(ft["body"][0], fs["body"][0])
    body_vel = VEL_WEIGHT * cdist(ft["body"][1], fs["body"][1])
    cost = body_pos + body_vel
    parts = {}   # 診斷用：各手的座標誤差、速度誤差與缺失/多餘懲罰矩陣
    for name, tm, sm in (("left", tl, sl), ("right", tr, sr)):
        both = tm[:, None] & sm[None, :]
        h_pos = np.where(both, cdist(ft[name][0], fs[name][0]), 0.0)
        h_vel = np.where(both, VEL_WEIGHT * cdist(ft[name][1], fs[name][1]), 0.0)
        h_pen = (MISS_PENALTY * (tm[:, None] & ~sm[None, :])
                 + EXTRA_HAND_PENALTY * (~tm[:, None] & sm[None, :]))
        cost += h_pos + h_vel + h_pen
        parts[name] = {"pos": h_pos, "vel": h_vel, "pen": h_pen, "tm": tm, "sm": sm}
    radius = max(1, int(round(BAND_RATIO * N_RESAMPLE)))
    total, length, path = _dtw_band(cost, radius)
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

    score = round(float(max(0.0, score)), 1)
    diagnostics = _diagnose(score, reason, cost, path, body_pos, body_vel, parts,
                            radius, teacher_frames, sl, sr)
    return {"score": score, "message": message, "reason": reason,
            "avg_dist": round(avg_dist, 3), "diagnostics": diagnostics}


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
