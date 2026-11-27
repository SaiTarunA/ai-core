"""Local development only: act as a trusted caller (the Node backend) and sign user tokens.

    uv run python scripts/dev_user_token.py keygen
        Creates a throwaway key pair in .local/ (git-ignored) and prints the line to put in
        .env.api. Never use this key anywhere but your own machine.

    uv run python scripts/dev_user_token.py mint --site-id 1 --archive-id 1001 --agent-id alice
        Prints a token valid for 60 seconds. Example:
        curl -H "Authorization: Bearer $(uv run python scripts/dev_user_token.py mint ...)" \\
             http://localhost:8000/v1/agent/whoami
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import uuid
from pathlib import Path

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

KEY_FILE = Path(".local/dev-signing-key.pem")
KEY_ID = "dev-local"
ISSUER = "streams-node"  # the caller this dev key stands in for


def keygen() -> None:
    if KEY_FILE.exists():
        sys.exit(f"{KEY_FILE} already exists; delete it first to make a new one.")
    key = ec.generate_private_key(ec.SECP256R1())
    KEY_FILE.parent.mkdir(exist_ok=True)
    KEY_FILE.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    der = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    keys = json.dumps({KEY_ID: {"issuer": ISSUER, "public_key": base64.b64encode(der).decode()}})
    sys.stdout.write(f"Add this line to .env.api:\nAI_CORE_USER_TOKEN_KEYS={keys}\n")


def mint(site_id: str, archive_id: str, agent_id: str, site_name: str) -> None:
    if not KEY_FILE.exists():
        sys.exit("No dev key yet: run `keygen` first.")
    key = serialization.load_pem_private_key(KEY_FILE.read_bytes(), password=None)
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": "ai-core",
        "sub": archive_id,
        "site_id": site_id,
        "agent_id": agent_id,
        "site_name": site_name,
        "iat": now,
        "exp": now + 60,
        "jti": uuid.uuid4().hex,
    }
    sys.stdout.write(jwt.encode(claims, key, algorithm="ES256", headers={"kid": KEY_ID}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("keygen")
    mint_parser = commands.add_parser("mint")
    mint_parser.add_argument("--site-id", default="1")
    mint_parser.add_argument("--archive-id", default="1001")
    mint_parser.add_argument("--agent-id", default="dev-user")
    mint_parser.add_argument("--site-name", default="Dev Site")
    args = parser.parse_args()
    if args.command == "keygen":
        keygen()
    else:
        mint(args.site_id, args.archive_id, args.agent_id, args.site_name)


if __name__ == "__main__":
    main()
