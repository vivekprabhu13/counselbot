import hmac
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]          # the counselbot folder
USERS_PATH = ROOT / "data" / "veridian_legal_dataset" / "users_seed.json"

load_dotenv(ROOT / ".env")
JWT_SECRET = os.environ["JWT_SECRET"]               # fails loudly if it's missing
ALGORITHM = "HS256"
TOKEN_HOURS = 8

USERS = {u["username"]: u for u in json.loads(USERS_PATH.read_text(encoding="utf-8"))}


def authenticate(username: str, password: str) -> dict | None:
    """Return the user record if the password matches, otherwise None."""
    user = USERS.get(username)
    if user and hmac.compare_digest(user["password"].encode(), password.encode()):
        return user
    return None


def create_token(user: dict) -> str:
    """Sign a token carrying the user's identity, role and matters."""
    payload = {
        "sub": user["username"],
        "role": user["role"],
        "matters": user["matters"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)


def decode_token(token: str) -> dict | None:
    """Return the payload, or None if the token is tampered with or expired."""
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        return None


if __name__ == "__main__":
    assert authenticate("adv.nair", "wrong") is None
    user = authenticate("adv.nair", "demo@123")
    token = create_token(user)

    payload = decode_token(token)
    print(payload)

    middle = len(token) // 2
    swapped = "A" if token[middle] != "A" else "B"
    tampered = token[:middle] + swapped + token[middle + 1:]
    assert decode_token(tampered) is None
    print("auth ok")