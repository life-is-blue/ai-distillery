#!/usr/bin/env python3
"""Shared redaction rules for egress (LLM / WeCom) and secret scanning.

Single source of truth for credential patterns: the pipeline sanitizes content
before it leaves the machine, and `python3 ai_sanitize.py --scan` uses the same
patterns to block new plaintext credentials from entering git.

Stdlib only, no side effects on import. Replacements are idempotent: redacted
markers never match any pattern again.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

# Credential patterns, most specific first. Replacements keep surrounding syntax
# (URLs, header names, key names) so prompts stay legible to the LLM.
SECRET_PATTERNS = [
    ("private_key", re.compile(
        r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    ), "[REDACTED:PRIVATE_KEY]"),
    ("provider_key", re.compile(
        r"(?<![A-Za-z0-9])(?:sk|pk|rk)-(?:proj-|ant-|api-|live-|test-)?[A-Za-z0-9_-]{20,}"
    ), "[REDACTED:API_KEY]"),
    ("github_token", re.compile(
        r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"
    ), "[REDACTED:GITHUB_TOKEN]"),
    ("slack_token", re.compile(
        r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}"
    ), "[REDACTED:SLACK_TOKEN]"),
    ("google_api_key", re.compile(
        r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}"
    ), "[REDACTED:GOOGLE_API_KEY]"),
    ("aws_access_key", re.compile(
        r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}"
    ), "[REDACTED:AWS_KEY]"),
    ("url_userinfo", re.compile(
        r"(https?://)[^/\s:@\"']+:[^/\s@\"']+@"
    ), r"\1[REDACTED:AUTH]@"),
    ("wecom_webhook", re.compile(
        r"(qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=)[A-Za-z0-9_-]{8,}"
    ), r"\1[REDACTED:WEBHOOK_KEY]"),
    ("bearer_token", re.compile(
        r"(?<![A-Za-z0-9])(Bearer\s+)[A-Za-z0-9._~+/-]{20,}=*"
    ), r"\1[REDACTED:TOKEN]"),
    ("secret_assignment", re.compile(
        r"(?i)(\b(?:api[\s_-]?key|secret[\s_-]?key|access[\s_-]?key|access[\s_-]?token|auth[\s_-]?token|password|passwd)\b\s*[:=]\s*[\"']?)([A-Za-z0-9._~+/=-]{12,})(?![\w.~+/=-]|\s*\()"
    ), r"\1[REDACTED:SECRET]"),
]

# Internal hostnames are not credentials, but identifying them leaks internal
# topology to external LLM endpoints. Redacted for egress; not flagged by --scan.
HOST_PATTERNS = [
    ("internal_host", re.compile(
        r"(?<![A-Za-z0-9-])[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:oa\.com|woa\.com|tencent\.com)\b"
    ), "[INTERNAL_HOST]"),
]


def sanitize(text: str) -> str:
    """Replace credentials and internal hostnames with typed markers."""
    if not text:
        return text
    for _, pattern, repl in SECRET_PATTERNS + HOST_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def find_secrets(text: str) -> list[str]:
    """Return names of credential patterns matched in `text` (no secret values)."""
    return [name for name, pattern, _ in SECRET_PATTERNS if pattern.search(text)]


def _scan_paths(paths: list[str], staged: bool) -> int:
    if staged:
        res = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            print(f"git diff failed: {res.stderr.strip()}", file=sys.stderr)
            return 1
        files = [Path(p) for p in res.stdout.splitlines() if p]
    else:
        files = []
        for p in paths:
            path = Path(p)
            if path.is_dir():
                files.extend(f for f in sorted(path.rglob("*")) if f.is_file())
            elif path.is_file():
                files.append(path)

    findings = 0
    for f in files:
        if ".git" in f.parts or f.suffix in (".png", ".jpg", ".gif", ".pyc", ".pdf"):
            continue
        # Synthetic credential fixtures for sanitizer tests — not live secrets.
        if f.as_posix() == "tests/test_sanitize.py":
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name in sorted(set(find_secrets(text))):
            # Report pattern name only — never echo the matched credential.
            print(f"{f}: [{name}]", file=sys.stderr)
            findings += 1
    if findings:
        print(f"scan-secrets: {findings} finding(s); rotate and redact before committing",
              file=sys.stderr)
        return 1
    return 0


def main():
    p = argparse.ArgumentParser(description="Redact egress content or scan files for secrets")
    p.add_argument("--scan", nargs="*", default=None, metavar="PATH",
                   help="scan given files/dirs for credentials (default: staged files)")
    p.add_argument("--staged", action="store_true", help="scan git staged files (default when --scan has no paths)")
    args = p.parse_args()
    if args.scan is None and not args.staged:
        # `python3 ai_sanitize.py` with no args is a no-op; explicit flags avoid
        # accidentally treating normal invocations as scans.
        p.error("use --scan [PATH ...] or --staged")
    sys.exit(_scan_paths(args.scan or [], staged=args.staged or not args.scan))


if __name__ == "__main__":
    main()
