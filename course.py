"""課程資料：翻譯對照表、單元劃分、學習進度儲存。"""
import json
import os

import numpy as np

TRANSLATIONS_PATH = "translations.json"
PROGRESS_PATH = "learning_progress.json"
PASS_SCORE = 80.0

UNIT_NAMES = ("Unit 1 基礎短句", "Unit 2 日常表達", "Unit 3 進階長句")


def load_translations(path=TRANSLATIONS_PATH):
    """回傳 {clip_id: {"zh_tw": str, "note": str}}。檔案不存在時回傳空字典。"""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_units(items, n_units=3):
    """
    items: [(clip_id, sentence, frame_count), ...]
    依影片幀數 (動作長度) 由短到長，均分成 n_units 個單元。
    回傳 [{"name": str, "clips": [(clip_id, sentence, frame_count), ...]}, ...]
    """
    ordered = sorted(items, key=lambda x: (x[2], x[0]))
    groups = np.array_split(np.arange(len(ordered)), n_units)
    units = []
    for k, idx in enumerate(groups):
        if len(idx) == 0:
            continue
        units.append({"name": UNIT_NAMES[k] if k < len(UNIT_NAMES) else f"Unit {k + 1}",
                      "clips": [ordered[i] for i in idx]})
    return units


class ProgressStore:
    """以本機 JSON 檔記錄每個句子的歷史最高分與練習次數。"""

    def __init__(self, path=PROGRESS_PATH):
        self.path = path
        self.data = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except (OSError, ValueError):
                self.data = {}

    def best(self, clip_id):
        return float(self.data.get(clip_id, {}).get("best", 0.0))

    def attempts(self, clip_id):
        return int(self.data.get(clip_id, {}).get("attempts", 0))

    def passed(self, clip_id):
        return self.best(clip_id) >= PASS_SCORE

    def record(self, clip_id, score):
        """記錄一次成績，回傳是否刷新最高分。"""
        entry = self.data.setdefault(clip_id, {"best": 0.0, "attempts": 0})
        entry["attempts"] += 1
        improved = score > entry["best"]
        if improved:
            entry["best"] = float(score)
        self._save()
        return improved

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)
