"""Local development only: connect YOUR Google Drive to your local ai-core, and check a file.

ai-core reads Drive with each user's stored connection; locally, AI_CORE_GOOGLE__DEV_REFRESH_TOKEN
(refused outside local) makes every caller use one Google account instead. This script gets that
token for your own account, with the OAuth client in .env.api (AI_CORE_GOOGLE__CLIENT_ID / SECRET).

    uv run python scripts/dev_google_token.py connect
        Prints a Google sign-in link. Open it, sign in with the account whose Drive you want to use,
        allow read-only access. Google sends the browser back to http://localhost:8000/auth/callback
        (it must be one of the client's Authorized redirect URIs), where this script waits: stop
        ai-core first, it uses the same port. The refresh token is written to .env.api, never
        printed. Then start ai-core again.

    uv run python scripts/dev_google_token.py check --file-link "https://docs.google.com/document/d/<id>/edit"
        With the saved token: which Google account it is, the file's name and type, and a test
        download (only its size is printed). Use it on the file you will try in the app.
"""

from __future__ import annotations

import argparse
import re
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from ai_core.config import get_api_settings
from ai_core.features.google_drive.google_api.client import file_id_from_link

ENV_FILE = Path(".env.api")
TOKEN_SETTING = "AI_CORE_GOOGLE__DEV_REFRESH_TOKEN"
REDIRECT_URI = "http://localhost:8000/auth/callback"
SCOPES = "https://www.googleapis.com/auth/drive.readonly openid email"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE = "https://www.googleapis.com/drive/v3/files"
# Google Docs, Sheets, Slides have no bytes of their own: a test export instead of a download.
EXPORT_AS = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}


def _client() -> tuple[str, str]:
    google = get_api_settings().google
    if google is None:
        sys.exit("AI_CORE_GOOGLE__CLIENT_ID / CLIENT_SECRET / TOKEN_ENCRYPTION_KEYS are not set in .env.api")
    return google.client_id, google.client_secret.get_secret_value()


def _save_refresh_token(token: str) -> None:
    text = ENV_FILE.read_text(encoding="utf-8")
    line = f"{TOKEN_SETTING}={token}"
    text, count = re.subn(rf"(?m)^#?\s*{TOKEN_SETTING}=.*$", lambda _: line, text)
    if count == 0:
        text = text.rstrip("\n") + f"\n{line}\n"
    ENV_FILE.write_text(text, encoding="utf-8")


def connect() -> None:
    client_id, client_secret = _client()
    state = secrets.token_urlsafe(24)
    link = (
        AUTH_URL
        + "?"
        + urlencode(
            {
                "client_id": client_id,
                "redirect_uri": REDIRECT_URI,
                "response_type": "code",
                "scope": SCOPES,
                "access_type": "offline",  # a refresh token
                "prompt": "consent",  # always a new refresh token, also when you connected before
                "state": state,
            }
        )
    )
    result: dict[str, str] = {}

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            url = urlsplit(self.path)
            if url.path != "/auth/callback":
                self.send_error(404)
                return
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if query.get("state") != state:
                result["error"] = "state mismatch (not the sign-in this script started)"
            elif "error" in query:
                result["error"] = query["error"]
            else:
                result["code"] = query.get("code", "")
            ok = "code" in result
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            message = "Connected. You can close this tab." if ok else "Failed: " + result["error"]
            self.wfile.write(message.encode())
            threading.Thread(target=self.server.shutdown, daemon=True).start()

        def log_message(self, *args: object) -> None:  # no request lines (they hold the code)
            pass

    try:
        server = HTTPServer(("127.0.0.1", 8000), Callback)
    except OSError:
        sys.exit("Port 8000 is in use: stop ai-core first (it uses the same port), then run this again.")
    print("Open this link, sign in with the Google account whose Drive you want to use, and allow access:\n")
    print(link + "\n")
    print(f"Waiting for Google at {REDIRECT_URI} ... (Ctrl+C to cancel)")
    server.serve_forever()

    if "code" not in result:
        sys.exit("Not connected: " + result.get("error", "no answer"))
    response = httpx.post(
        TOKEN_URL,
        timeout=20,
        data={
            "code": result["code"],
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        },
    )
    body = response.json()
    if response.status_code != 200 or not body.get("refresh_token"):
        error = f"{body.get('error')} {body.get('error_description', '')}"
        sys.exit(f"Google did not issue a refresh token: {error}")
    _save_refresh_token(body["refresh_token"])
    print(f"Saved {TOKEN_SETTING} in {ENV_FILE} (scope: {body.get('scope')}).")
    print("Start ai-core again, then try: uv run python scripts/dev_google_token.py check --file-link <link>")


def check(file_link: str | None, file_id: str | None) -> None:
    client_id, client_secret = _client()
    google = get_api_settings().google
    assert google is not None
    if google.dev_refresh_token is None:
        sys.exit(f"{TOKEN_SETTING} is not set: run `scripts/dev_google_token.py connect` first.")
    response = httpx.post(
        TOKEN_URL,
        timeout=20,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": google.dev_refresh_token.get_secret_value(),
            "grant_type": "refresh_token",
        },
    )
    body = response.json()
    if response.status_code != 200:
        sys.exit(
            f"Google refused the refresh token: {body.get('error')} {body.get('error_description', '')}\n"
            "(issued to another client, revoked, or expired: run `connect` again)"
        )
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    print(f"1. token     OK, scope: {body.get('scope')}")
    who = httpx.get("https://openidconnect.googleapis.com/v1/userinfo", headers=headers, timeout=20)
    print(f"2. account   {who.json().get('email', '(no email scope)') if who.status_code == 200 else '-'}")

    if file_link:
        file_id = file_id_from_link(file_link)
        if file_id is None:
            sys.exit("3. file      not a link to a Google Drive file")
    if not file_id:
        return
    meta = httpx.get(
        f"{DRIVE}/{file_id}",
        params={"fields": "id,name,mimeType,size,capabilities/canDownload", "supportsAllDrives": "true"},
        headers=headers,
        timeout=20,
    )
    if meta.status_code != 200:
        error = (
            meta.json().get("error", {})
            if meta.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        reasons = [e.get("reason") for e in error.get("errors", [])]
        if "accessNotConfigured" in reasons:
            sys.exit(
                f"3. file      {meta.status_code}: the Google Drive API is not enabled in the client's "
                f"project: {error.get('message', '')[:300]}"
            )
        sys.exit(
            f"3. file      {meta.status_code} {reasons}: this Google account cannot open the file ({file_id})"
        )
    info = meta.json()
    print(f"3. file      {info['name']} | {info['mimeType']} | id {info['id']}")
    export = EXPORT_AS.get(info["mimeType"])
    url, params = (
        (f"{DRIVE}/{file_id}/export", {"mimeType": export})
        if export
        else (f"{DRIVE}/{file_id}", {"alt": "media", "supportsAllDrives": "true"})
    )
    download = httpx.get(url, params=params, headers=headers, timeout=60, follow_redirects=True)
    if download.status_code != 200:
        sys.exit(f"4. download  {download.status_code}: {download.text[:200]}")
    exported = f" (exported as {export})" if export else ""
    print(f"4. download  OK, {len(download.content)} bytes{exported}")
    print("Ready: use this file's link in the app (streams-ai .env.local: VITE_DEV_DRIVE_FILE_LINK).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("connect", help="sign in with Google and save the refresh token in .env.api")
    checker = sub.add_parser("check", help="check the saved token, and optionally a file")
    checker.add_argument("--file-link")
    checker.add_argument("--file-id")
    args = parser.parse_args()
    if args.command == "connect":
        connect()
    else:
        check(args.file_link, args.file_id)


if __name__ == "__main__":
    main()
