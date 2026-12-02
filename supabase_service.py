"""
使用者與學習進度的服務抽象層 (Service Layer)。

UI 只需要呼叫下面五個函式，不必知道資料存在哪裡：
    register_user / login_user / logout_user / get_user_progress / save_user_progress

後端會自動選擇：
    * Supabase 雲端模式：.env 內有有效的 SUPABASE_URL 與 SUPABASE_ANON_KEY，且已安裝 supabase 套件。
    * 本機備援模式    ：否則使用 local_users.json 與 learning_progress.json。
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from course import PASS_SCORE

LOCAL_USERS_PATH = "local_users.json"
LOCAL_PROGRESS_PATH = "learning_progress.json"
PROGRESS_TABLE = "learning_progress"

MODE_SUPABASE = "supabase"
MODE_LOCAL = "local"
STATUS_TEXT = {
    MODE_SUPABASE: "已連線至 Supabase 雲端",
    MODE_LOCAL: "本機測試模式（待綁定 Supabase）",
}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL_RE = re.compile(r"^https://[a-z0-9-]+\.supabase\.(co|in)/?$", re.IGNORECASE)
MIN_PASSWORD_LEN = 6
PBKDF2_ITERATIONS = 200_000


class AuthError(Exception):
    """可直接顯示給使用者看的錯誤訊息。"""


class NeedsConfirmation(AuthError):
    """註冊成功，但需要先到信箱驗證才能登入 (Supabase 開啟 Email 驗證時)。"""


@dataclass
class UserSession:
    user_id: str
    email: str
    display_name: str
    mode: str


def _now():
    return datetime.now(timezone.utc).isoformat()


def _validate(email, password, display_name=None, registering=False):
    email = (email or "").strip().lower()
    if not _EMAIL_RE.match(email):
        raise AuthError("請輸入有效的 Email")
    if len(password or "") < MIN_PASSWORD_LEN:
        raise AuthError(f"密碼至少需要 {MIN_PASSWORD_LEN} 個字元")
    if registering:
        display_name = (display_name or "").strip() or email.split("@")[0]
    return email, display_name


def _merge_progress(old, score, unit_name):
    """依新成績更新單一句子的紀錄 (最高分、練習次數)。"""
    old = old or {}
    best = max(float(old.get("best_score", 0.0)), float(score))
    entry = {
        "unit_name": unit_name,
        "best_score": round(best, 1),
        "attempts": int(old.get("attempts", 0)) + 1,
        "updated_at": _now(),
    }
    entry["passed"] = entry["best_score"] >= PASS_SCORE
    return entry


# --------------------------------------------------
# 本機備援後端
# --------------------------------------------------
def _read_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS).hex()


class LocalBackend:
    mode = MODE_LOCAL

    def register(self, email, password, display_name):
        email, display_name = _validate(email, password, display_name, registering=True)
        users = _read_json(LOCAL_USERS_PATH)
        if email in users:
            raise AuthError("此 Email 已註冊，請直接登入")
        salt = secrets.token_bytes(16)
        users[email] = {
            "user_id": str(uuid.uuid4()),
            "display_name": display_name,
            "salt": salt.hex(),
            "hash": _hash_password(password, salt),
            "created_at": _now(),
        }
        _write_json(LOCAL_USERS_PATH, users)
        u = users[email]
        return UserSession(u["user_id"], email, display_name, self.mode)

    def login(self, email, password):
        email, _ = _validate(email, password)
        u = _read_json(LOCAL_USERS_PATH).get(email)
        if not u:
            raise AuthError("Email 或密碼錯誤")
        expected = _hash_password(password, bytes.fromhex(u["salt"]))
        if not hmac.compare_digest(expected, u["hash"]):
            raise AuthError("Email 或密碼錯誤")
        return UserSession(u["user_id"], email, u["display_name"], self.mode)

    def logout(self):
        return None

    def get_progress(self, user_id):
        return dict(_read_json(LOCAL_PROGRESS_PATH).get(user_id, {}))

    def save_progress(self, user_id, clip_id, unit_name, score):
        data = _read_json(LOCAL_PROGRESS_PATH)
        mine = data.setdefault(user_id, {})
        mine[clip_id] = _merge_progress(mine.get(clip_id), score, unit_name)
        _write_json(LOCAL_PROGRESS_PATH, data)
        return mine[clip_id]


# --------------------------------------------------
# Supabase 雲端後端
# --------------------------------------------------
_FRIENDLY = (
    ("invalid login credentials", "Email 或密碼錯誤"),
    ("already registered", "此 Email 已註冊，請直接登入"),
    ("email not confirmed", "請先到信箱點擊驗證連結後再登入"),
    ("password should be at least", f"密碼至少需要 {MIN_PASSWORD_LEN} 個字元"),
    ("rate limit", "操作太頻繁，請稍後再試"),
)


def _friendly(exc):
    text = str(exc)
    for key, msg in _FRIENDLY:
        if key in text.lower():
            return AuthError(msg)
    return AuthError(f"雲端服務錯誤：{text}")


class SupabaseBackend:
    mode = MODE_SUPABASE

    def __init__(self, client):
        self.client = client

    def _session(self, user, fallback_email, mode):
        meta = getattr(user, "user_metadata", None) or {}
        email = getattr(user, "email", None) or fallback_email
        name = meta.get("display_name") or email.split("@")[0]
        return UserSession(str(user.id), email, name, mode)

    def register(self, email, password, display_name):
        email, display_name = _validate(email, password, display_name, registering=True)
        try:
            res = self.client.auth.sign_up({
                "email": email, "password": password,
                "options": {"data": {"display_name": display_name}},
            })
        except Exception as exc:
            raise _friendly(exc)
        if res.user is None:
            raise AuthError("註冊失敗，請稍後再試")
        if res.session is None:
            raise NeedsConfirmation("註冊成功！請到信箱點擊驗證連結後再登入。")
        return self._session(res.user, email, self.mode)

    def login(self, email, password):
        email, _ = _validate(email, password)
        try:
            res = self.client.auth.sign_in_with_password({"email": email, "password": password})
        except Exception as exc:
            raise _friendly(exc)
        return self._session(res.user, email, self.mode)

    def logout(self):
        try:
            self.client.auth.sign_out()
        except Exception:
            pass

    def get_progress(self, user_id):
        try:
            rows = (self.client.table(PROGRESS_TABLE).select("*")
                    .eq("user_id", user_id).execute().data) or []
        except Exception as exc:
            raise AuthError(f"讀取雲端進度失敗：{exc}")
        return {r["clip_id"]: {
            "unit_name": r.get("unit_name"),
            "best_score": float(r.get("best_score", 0.0)),
            "attempts": int(r.get("attempts", 0)),
            "updated_at": r.get("updated_at"),
            "passed": bool(r.get("passed", float(r.get("best_score", 0.0)) >= PASS_SCORE)),
        } for r in rows}

    def save_progress(self, user_id, clip_id, unit_name, score):
        try:
            rows = (self.client.table(PROGRESS_TABLE).select("best_score,attempts")
                    .eq("user_id", user_id).eq("clip_id", clip_id).execute().data) or []
            entry = _merge_progress(rows[0] if rows else None, score, unit_name)
            self.client.table(PROGRESS_TABLE).upsert({
                "user_id": user_id, "clip_id": clip_id, "unit_name": unit_name,
                "best_score": entry["best_score"], "attempts": entry["attempts"],
                "updated_at": entry["updated_at"],
            }, on_conflict="user_id,clip_id").execute()
        except Exception as exc:
            raise AuthError(f"儲存雲端進度失敗：{exc}")
        return entry


# --------------------------------------------------
# 後端選擇
# --------------------------------------------------
_backend = None
_env_loaded = False


def _supabase_config():
    """回傳 (url, key)；設定無效或仍是範例值時回傳 None。"""
    global _env_loaded
    if not _env_loaded:
        if load_dotenv is not None:
            load_dotenv()
        _env_loaded = True
    url = (os.environ.get("SUPABASE_URL") or "").strip()
    key = (os.environ.get("SUPABASE_ANON_KEY") or "").strip()
    if not _URL_RE.match(url) or len(key) < 20 or key.lower().startswith(("your", "<")):
        return None
    return url, key


def _create_backend():
    cfg = _supabase_config()
    if cfg:
        try:
            from supabase import create_client
            return SupabaseBackend(create_client(*cfg))
        except Exception:
            pass  # 套件缺失或金鑰格式錯誤：退回本機模式
    return LocalBackend()


def get_backend():
    global _backend
    if _backend is None:
        _backend = _create_backend()
    return _backend


def reset_backend(backend=None):
    """測試用：強制指定或重新偵測後端。"""
    global _backend
    _backend = backend


def get_mode():
    return get_backend().mode


def status_text():
    return STATUS_TEXT[get_mode()]


# --------------------------------------------------
# 對外介面 (UI 只使用這五個函式)
# --------------------------------------------------
def register_user(email, password, display_name=None):
    return get_backend().register(email, password, display_name)


def login_user(email, password):
    return get_backend().login(email, password)


def logout_user():
    return get_backend().logout()


def get_user_progress(user_id):
    """回傳 {clip_id: {unit_name, best_score, attempts, updated_at, passed}}。"""
    return get_backend().get_progress(user_id)


def save_user_progress(user_id, clip_id, unit_name, score):
    """記錄一次成績 (更新最高分與練習次數)，回傳該句更新後的紀錄。"""
    return get_backend().save_progress(user_id, clip_id, unit_name, score)
