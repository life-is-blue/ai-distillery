"""Tests for egress redaction and secret scanning (P0/P1 security layer)."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

import ai_engine
import ai_report
import ai_sanitize


SAMPLE_SECRET = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
SAMPLE_AWS = "AKIAABCDEFGHIJKLMNOP"
SAMPLE_GH = "gho_abcdefghijklmnopqrstuvwxyz012345"
SAMPLE_BEARER = "abcdefghijklmnopqrstuvwxyz123456"
SAMPLE_WECOM_KEY = "abcd-1234-efgh-5678"


class SanitizeTests(unittest.TestCase):
    def test_redacts_credential_types(self):
        cases = [
            ("sk key", SAMPLE_SECRET, "[REDACTED:API_KEY]"),
            ("github", SAMPLE_GH, "[REDACTED:GITHUB_TOKEN]"),
            ("aws", SAMPLE_AWS, "[REDACTED:AWS_KEY]"),
            ("bearer", f"Authorization: Bearer {SAMPLE_BEARER}", "[REDACTED:TOKEN]"),
            ("wecom", f"https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key={SAMPLE_WECOM_KEY}",
             "[REDACTED:WEBHOOK_KEY]"),
            ("url auth", f"https://user:{SAMPLE_GH}@github.com", "[REDACTED:AUTH]@"),
            ("assignment", f'api_key = "{SAMPLE_BEARER}"', "[REDACTED:SECRET]"),
            ("spaced assignment", f"secret key : {SAMPLE_BEARER}", "[REDACTED:SECRET]"),
            ("private key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
             "[REDACTED:PRIVATE_KEY]"),
            ("internal host", "https://v2.open.venus.oa.com/v1", "[INTERNAL_HOST]"),
        ]
        for label, raw, marker in cases:
            with self.subTest(label=label):
                self.assertIn(marker, ai_sanitize.sanitize(raw))
        # Explicitly verify no raw credential value survives any case
        combined = "\n".join(c[1] for c in cases)
        for value in (SAMPLE_SECRET, SAMPLE_AWS, SAMPLE_GH, SAMPLE_BEARER, SAMPLE_WECOM_KEY):
            self.assertNotIn(value, ai_sanitize.sanitize("\n".join([c[1] for c in cases])))

    def test_idempotent(self):
        raw = f"key={SAMPLE_WECOM_KEY} {SAMPLE_SECRET} https://a.woa.com/x"
        once = ai_sanitize.sanitize(raw)
        self.assertEqual(ai_sanitize.sanitize(once), once)

    def test_no_false_positive_on_code(self):
        code = 'api_key = os.environ.get("LLM_API_KEY")\n'
        self.assertEqual(ai_sanitize.sanitize(code), code)
        self.assertEqual(ai_sanitize.find_secrets(code), [])

    def test_find_secrets_reports_names_only(self):
        self.assertEqual(
            ai_sanitize.find_secrets(f"token: {SAMPLE_SECRET}\n{SAMPLE_AWS}"),
            ["provider_key", "aws_access_key"],
        )

    def test_scan_file_reports_without_echoing_secret(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "leak.jsonl"
            p.write_text(f'{{"content": "{SAMPLE_SECRET}"}}\n', encoding="utf-8")
            stderr = StringIO()
            with redirect_stderr(stderr):
                rc = ai_sanitize._scan_paths([str(p)], staged=False)
            self.assertEqual(rc, 1)
            self.assertIn("provider_key", stderr.getvalue())
            self.assertNotIn(SAMPLE_SECRET, stderr.getvalue())


class EgressSanitizationTests(unittest.TestCase):
    @mock.patch.object(ai_engine, "_call_llm_auto", return_value="ok")
    def test_call_engine_sanitizes_before_http(self, llm_auto):
        ai_engine.call_engine(f"prompt with {SAMPLE_SECRET}", "system")
        sent_content, sent_system = llm_auto.call_args[0][0], llm_auto.call_args[0][1]
        self.assertNotIn(SAMPLE_SECRET, sent_content)
        self.assertIn("[REDACTED:API_KEY]", sent_content)
        self.assertEqual(sent_system, "system")

    @mock.patch.object(ai_engine, "_call_llm_auto", return_value="")
    @mock.patch.object(ai_engine, "_call_codex", return_value="ok")
    def test_call_engine_sanitizes_before_codex(self, codex, llm_auto):
        with mock.patch.dict(ai_engine.os.environ, {"LLM_ENGINE": "codex"}), \
             mock.patch.object(ai_engine.shutil, "which", return_value="/usr/bin/codex"):
            ai_engine._codex_enabled.cache_clear()
            ai_engine.call_engine(f"prompt with {SAMPLE_AWS}", "system")
        ai_engine._codex_enabled.cache_clear()
        self.assertNotIn(SAMPLE_AWS, codex.call_args[0][0])
        self.assertIn("[REDACTED:AWS_KEY]", codex.call_args[0][0])

    def test_wecom_send_sanitizes_payload(self):
        resp = mock.MagicMock()
        resp.read.return_value = b'{"errcode": 0}'
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda *a: None
        with mock.patch.dict(ai_report.os.environ, {"WECOM_WEBHOOK_URL": "https://example.invalid/hook"}), \
             mock.patch.object(ai_report, "urlopen", return_value=resp) as urlopen:
            self.assertTrue(ai_report._wecom_send(f"secret {SAMPLE_SECRET}", "Push"))
        body = json.loads(urlopen.call_args[0][0].data)
        content = body["markdown"]["content"]
        self.assertNotIn(SAMPLE_SECRET, content)
        self.assertIn("[REDACTED:API_KEY]", content)

    def test_alert_sanitizes_log_tail(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "cron.log"
            log.write_text(f"Error: leaked {SAMPLE_GH}\n", encoding="utf-8")
            args = mock.Mock(stage="harvest", log=str(log))
            with mock.patch.object(ai_report, "_wecom_send", return_value=True) as send:
                ai_report.cmd_alert(args)
        sent = send.call_args[0][0]
        self.assertNotIn(SAMPLE_GH, sent)
        self.assertIn("[REDACTED:GITHUB_TOKEN]", sent)


if __name__ == "__main__":
    unittest.main()
