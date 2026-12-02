"""課程資料：翻譯對照表與單元劃分。學習進度由 supabase_service 負責儲存。"""
import json
import os

TRANSLATIONS_PATH = "translations.json"
PASS_SCORE = 80.0

# 單元依資料集原本順序劃分 (清單索引，含頭不含尾)：
#   單元 1：第 1~16 句 (索引 0~15)
#   單元 2：第 17~38 句 (索引 16~37)
UNIT_SPECS = (
    ("學習手語時的技巧細節", 0, 16),
    ("小鳥照顧須知", 16, 38),
)


def load_translations(path=TRANSLATIONS_PATH):
    """回傳 {clip_id: {"zh_tw": str, "note": str}}。檔案不存在時回傳空字典。"""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_units(items, specs=UNIT_SPECS):
    """
    items: [(clip_id, sentence), ...]，必須維持資料集 (CSV) 的原始順序。
    依 UNIT_SPECS 的索引範圍切成單元，不做任何排序。
    回傳 [{"name": str, "clips": [(clip_id, sentence), ...]}, ...]；沒有句子的單元會被略過。
    """
    units = []
    for name, start, end in specs:
        clips = list(items[start:end])
        if clips:
            units.append({"name": name, "clips": clips})
    return units
