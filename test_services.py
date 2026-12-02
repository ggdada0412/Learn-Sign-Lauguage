"""服務層測試：python test_services.py
本機模式使用暫存資料夾；Supabase 模式以假的 client 驗證呼叫內容 (不需要真實金鑰)。"""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import supabase_service as svc


class LocalModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            mock.patch.object(svc, "LOCAL_USERS_PATH", os.path.join(self.tmp.name, "users.json")),
            mock.patch.object(svc, "LOCAL_PROGRESS_PATH", os.path.join(self.tmp.name, "progress.json")),
        ]
        for p in self.patches:
            p.start()
        svc.reset_backend(svc.LocalBackend())

    def tearDown(self):
        for p in self.patches:
            p.stop()
        svc.reset_backend(None)
        self.tmp.cleanup()

    def test_register_login_logout(self):
        s = svc.register_user("Alice@Example.com", "secret1", "小愛")
        self.assertEqual((s.email, s.display_name, s.mode), ("alice@example.com", "小愛", "local"))
        again = svc.login_user("alice@example.com", "secret1")
        self.assertEqual(again.user_id, s.user_id)
        svc.logout_user()

    def test_password_not_stored_in_plain_text(self):
        svc.register_user("a@b.co", "secret1", "A")
        with open(svc.LOCAL_USERS_PATH, encoding="utf-8") as f:
            self.assertNotIn("secret1", f.read())

    def test_errors(self):
        svc.register_user("a@b.co", "secret1", "A")
        with self.assertRaises(svc.AuthError):
            svc.register_user("a@b.co", "secret1", "A")      # 重複註冊
        with self.assertRaises(svc.AuthError):
            svc.login_user("a@b.co", "wrong-password")       # 密碼錯誤
        with self.assertRaises(svc.AuthError):
            svc.login_user("nobody@b.co", "secret1")         # 帳號不存在
        with self.assertRaises(svc.AuthError):
            svc.register_user("not-an-email", "secret1", "A")
        with self.assertRaises(svc.AuthError):
            svc.register_user("c@d.co", "123", "C")          # 密碼太短

    def test_progress_is_per_user(self):
        a = svc.register_user("a@b.co", "secret1", "A")
        b = svc.register_user("b@b.co", "secret1", "B")
        svc.save_user_progress(a.user_id, "clip1", "單元一", 70)
        e = svc.save_user_progress(a.user_id, "clip1", "單元一", 85)
        svc.save_user_progress(a.user_id, "clip1", "單元一", 60)
        mine = svc.get_user_progress(a.user_id)["clip1"]
        self.assertEqual((mine["best_score"], mine["attempts"], mine["passed"]), (85.0, 3, True))
        self.assertTrue(e["passed"])
        self.assertEqual(svc.get_user_progress(b.user_id), {})  # 另一個帳號沒有進度


class SupabaseModeTests(unittest.TestCase):
    def make_client(self, session=True):
        client = mock.MagicMock()
        user = SimpleNamespace(id="uid-1", email="a@b.co", user_metadata={"display_name": "小愛"})
        resp = SimpleNamespace(user=user, session=object() if session else None)
        client.auth.sign_up.return_value = resp
        client.auth.sign_in_with_password.return_value = resp
        return client

    def test_register_sends_display_name_metadata(self):
        client = self.make_client()
        backend = svc.SupabaseBackend(client)
        s = backend.register("A@B.co", "secret1", "小愛")
        client.auth.sign_up.assert_called_once_with({
            "email": "a@b.co", "password": "secret1",
            "options": {"data": {"display_name": "小愛"}}})
        self.assertEqual((s.user_id, s.display_name, s.mode), ("uid-1", "小愛", "supabase"))

    def test_register_needs_email_confirmation(self):
        backend = svc.SupabaseBackend(self.make_client(session=False))
        with self.assertRaises(svc.NeedsConfirmation):
            backend.register("a@b.co", "secret1", "小愛")

    def test_login_error_is_translated(self):
        client = self.make_client()
        client.auth.sign_in_with_password.side_effect = Exception("Invalid login credentials")
        with self.assertRaises(svc.AuthError) as ctx:
            svc.SupabaseBackend(client).login("a@b.co", "secret1")
        self.assertEqual(str(ctx.exception), "Email 或密碼錯誤")

    def test_save_progress_upserts_best_and_attempts(self):
        client = self.make_client()
        table = client.table.return_value
        table.select.return_value.eq.return_value.eq.return_value.execute.return_value.data = [
            {"best_score": 90.0, "attempts": 2}]
        entry = svc.SupabaseBackend(client).save_progress("uid-1", "clip1", "小鳥照顧須知", 75)
        self.assertEqual((entry["best_score"], entry["attempts"]), (90.0, 3))
        row = table.upsert.call_args.args[0]
        self.assertEqual((row["user_id"], row["clip_id"], row["unit_name"]),
                         ("uid-1", "clip1", "小鳥照顧須知"))
        self.assertNotIn("passed", row)   # passed 是資料庫的 generated column，不可寫入
        self.assertEqual(table.upsert.call_args.kwargs, {"on_conflict": "user_id,clip_id"})

    def test_get_progress_maps_rows(self):
        client = self.make_client()
        client.table.return_value.select.return_value.eq.return_value.execute.return_value.data = [
            {"clip_id": "c1", "unit_name": "U", "best_score": 82.5, "attempts": 4,
             "updated_at": "2026-01-01T00:00:00Z", "passed": True}]
        got = svc.SupabaseBackend(client).get_progress("uid-1")
        self.assertEqual(got["c1"]["best_score"], 82.5)
        self.assertTrue(got["c1"]["passed"])


class BackendSelectionTests(unittest.TestCase):
    def setUp(self):
        svc.reset_backend(None)

    def tearDown(self):
        svc.reset_backend(None)

    def pick(self, url, key):
        env = {"SUPABASE_URL": url, "SUPABASE_ANON_KEY": key}
        with mock.patch.object(svc, "_env_loaded", True), mock.patch.dict(os.environ, env):
            return svc._create_backend()

    def test_empty_or_placeholder_uses_local(self):
        self.assertEqual(self.pick("", "").mode, "local")
        self.assertEqual(self.pick("https://your-project.supabase.co", "your-anon-key-placeholder-xx").mode, "local")
        self.assertEqual(self.pick("http://localhost", "x" * 40).mode, "local")

    def test_valid_config_uses_supabase(self):
        fake = mock.MagicMock()
        with mock.patch("supabase.create_client", return_value=fake) as cc:
            backend = self.pick("https://abcdefghij.supabase.co", "k" * 40)
        self.assertEqual(backend.mode, "supabase")
        cc.assert_called_once_with("https://abcdefghij.supabase.co", "k" * 40)

    def test_client_failure_falls_back_to_local(self):
        with mock.patch("supabase.create_client", side_effect=Exception("boom")):
            backend = self.pick("https://abcdefghij.supabase.co", "k" * 40)
        self.assertEqual(backend.mode, "local")


if __name__ == "__main__":
    unittest.main(verbosity=2)
