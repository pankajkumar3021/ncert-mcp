"""
API key + secret authentication for the MCP HTTP transport.

Each client agent gets a key (client_id, sent as X-API-Key) and a secret
(sent as X-API-Secret). The secret is shown once at creation and stored only as
a salted PBKDF2-SHA256 hash in the mcp_clients table.

Admin CLI (run from src/):
  python mcp_auth.py create --name "tutor-agent"   # prints key and secret once
  python mcp_auth.py list
  python mcp_auth.py revoke --key mcp_xxx
"""

import argparse
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone

from db import get_db, init_db

PBKDF2_ITERATIONS = 200_000
KEY_HEADER = b"x-api-key"
SECRET_HEADER = b"x-api-secret"


def ensure_table() -> None:
    init_db()
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS mcp_clients (
                client_id   TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                salt        TEXT NOT NULL,
                secret_hash TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                revoked     INTEGER NOT NULL DEFAULT 0
            )
        """)


def _hash(secret: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, PBKDF2_ITERATIONS).hex()


def create_client(name: str) -> dict:
    """Create a client. Returns {'key', 'secret', 'name'}; the secret is not retrievable later."""
    ensure_table()
    key = "mcp_" + secrets.token_urlsafe(16)
    secret = secrets.token_urlsafe(32)
    salt = secrets.token_bytes(16)
    with get_db() as conn:
        conn.execute(
            "INSERT INTO mcp_clients(client_id, name, salt, secret_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (key, name, salt.hex(), _hash(secret, salt), datetime.now(timezone.utc).isoformat()),
        )
    return {"key": key, "secret": secret, "name": name}


def verify(key: str, secret: str) -> bool:
    if not key or not secret:
        return False
    with get_db() as conn:
        row = conn.execute(
            "SELECT salt, secret_hash, revoked FROM mcp_clients WHERE client_id = ?", (key,)
        ).fetchone()
    if row is None or row["revoked"]:
        # Still run a hash so unknown and known keys take similar time.
        _hash(secret, b"\x00" * 16)
        return False
    expected = row["secret_hash"]
    return hmac.compare_digest(_hash(secret, bytes.fromhex(row["salt"])), expected)


def revoke(key: str) -> bool:
    ensure_table()
    with get_db() as conn:
        cur = conn.execute("UPDATE mcp_clients SET revoked = 1 WHERE client_id = ?", (key,))
    return cur.rowcount > 0


def list_clients() -> list[dict]:
    ensure_table()
    with get_db() as conn:
        rows = conn.execute(
            "SELECT client_id, name, created_at, revoked FROM mcp_clients ORDER BY created_at"
        ).fetchall()
    return [dict(r) for r in rows]


class ApiKeyMiddleware:
    """ASGI middleware: rejects HTTP requests without a valid X-API-Key / X-API-Secret pair."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        key = headers.get(KEY_HEADER, b"").decode("latin-1")
        secret = headers.get(SECRET_HEADER, b"").decode("latin-1")
        if verify(key, secret):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"error": "invalid or missing X-API-Key / X-API-Secret"}).encode()
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", b'ApiKey realm="ncert-mcp"'),
            ],
        })
        await send({"type": "http.response.body", "body": body})


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Manage MCP client API keys")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--name", required=True)
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("--key", required=True)
    args = ap.parse_args()

    if args.cmd == "create":
        made = create_client(args.name)
        print(f"name:   {made['name']}")
        print(f"key:    {made['key']}")
        print(f"secret: {made['secret']}")
        print("Store the secret now; it cannot be shown again.")
    elif args.cmd == "list":
        for row in list_clients():
            status = "revoked" if row["revoked"] else "active"
            print(f"{row['client_id']}  {row['name']}  {status}  {row['created_at']}")
    elif args.cmd == "revoke":
        print("revoked" if revoke(args.key) else "no such key")


if __name__ == "__main__":
    _cli()
