"""
評分驗證：印出 4 種情境的分數。
學生資料用 MediaPipe 處理老師的 mp4 取得 (與桌面程式同一條管線)，
結果快取在 scenario_cache/，第二次執行不需重跑 MediaPipe。
"""
import os
import sys
import numpy as np
import cv2

import desktop_app as d
from normalization import normalize_sequence
from load_how2sign_skeleton import load_clip_keypoints, DEFAULT_BASE_DIR
import test_pipeline as tp

CACHE = "scenario_cache"
rng = np.random.default_rng(0)


def mediapipe_sequence(clip_id):
    path = os.path.join(CACHE, clip_id + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["pts"], z["lv"], z["rv"]
    os.makedirs(CACHE, exist_ok=True)
    landmarker = d.create_landmarker()  # 每支影片用新的，避免跨影片追蹤與時間戳衝突
    cap = cv2.VideoCapture(os.path.join(d.VIDEO_DIR, clip_id + ".mp4"))
    pts, lv, rv, t = [], [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t += 41
        h, w = f.shape[:2]
        img = d.mp.Image(image_format=d.mp.ImageFormat.SRGB,
                         data=np.ascontiguousarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        r = landmarker.detect_for_video(img, t)
        p, l, rr, _ = d.mediapipe_to_openpose67(r, w, h)
        pts.append(p), lv.append(l), rv.append(rr)
    pts, lv, rv = np.array(pts), np.array(lv), np.array(rv)
    landmarker.close()
    np.savez(path, pts=pts, lv=lv, rv=rv)
    return pts, lv, rv


def student_from_raw(raw):
    return normalize_sequence(*raw)


def summarize(name, scores, lo, hi):
    a = np.array(scores)
    ok = np.mean((a >= lo) & (a <= hi))
    print(f"{name:<34} n={len(a):<3} min={a.min():5.1f} median={np.median(a):5.1f} "
          f"max={a.max():5.1f}  目標 {lo}~{hi}  達標率 {ok:.0%}")


def main(max_clips=None):
    clips = [c for _, c in d.list_available_clips()]
    if max_clips:
        clips = clips[:max_clips]
    teachers, students = {}, {}
    for c in clips:
        teachers[c] = load_clip_keypoints(os.path.join(DEFAULT_BASE_DIR, c))
        students[c] = student_from_raw(mediapipe_sequence(c))
        print("loaded", c, teachers[c][0].shape, students[c][0].shape, flush=True)

    same, cross, still_nohand, still_hand, shake = [], [], [], [], []
    for a in clips:
        ts, tl, tr = teachers[a]
        ss, sl, sr = students[a]
        same.append(tp.evaluate(ts, ss, tl, tr, sl, sr)["score"])
        for b in clips:
            if b != a:
                bs, bl, br = teachers[b]
                cross.append(tp.evaluate(bs, ss, bl, br, sl, sr)["score"])

        # (3a) 坐著不動、雙手不在鏡頭內：身體靜止 + 輕微抖動，手部全缺失
        n = len(ss)
        body = np.repeat(ss[:1], n, axis=0) + rng.normal(0, 0.002, ss.shape)
        none = np.zeros(n, dtype=bool)
        still_nohand.append(tp.evaluate(ts, body, tl, tr, none, none)["score"])

        # (3b) 手有被偵測到但完全放著不動 (放在腿上)
        rest = body.copy()
        rest[:, 25:67, 0] = ss[:, 25:67, 0].mean()
        rest[:, 25:67, 1] = 2.0
        rest[:, 25:67] += rng.normal(0, 0.003, rest[:, 25:67].shape)
        allv = np.ones(n, dtype=bool)
        still_hand.append(tp.evaluate(ts, rest, tl, tr, allv, allv)["score"])

        # (4) 隨機高頻率亂晃：每幀手部在胸前附近隨機位置，皆「偵測到」
        wild = body.copy()
        wild[:, 25:67] = rng.uniform([-1.5, -0.5], [1.5, 1.5], (n, 42, 2)) * 1.0
        shake.append(tp.evaluate(ts, wild, tl, tr, allv, allv)["score"])

    print()
    summarize("(1) 同一支老師影片", same, 90, 100)
    summarize("(2) 另一個句子的老師影片", cross, 30, 55)
    summarize("(3a) 雙手不在鏡頭內", still_nohand, 0, 15)
    summarize("(3b) 手在鏡頭內但靜止不動", still_hand, 0, 15)
    summarize("(4) 隨機高頻亂晃", shake, 0, 30)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
