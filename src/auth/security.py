"""Password hashing and access-token signing/verification. Pure functions —
no storage access, so this module has no dependency to inject."""

from datetime import UTC, datetime, timedelta

import jwt
from passlib.context import CryptContext

from auth.settings import get_auth_settings

_pwd_context = CryptContext(schemes=["argon2"], deprecated="auto")


def hash_password(password: str) -> str:
    return _pwd_context.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return _pwd_context.verify(password, hashed_password)


def create_access_token(user_id: int) -> str:
    settings = get_auth_settings()
    expires_at = datetime.now(UTC) + timedelta(minutes=settings.jwt_access_token_expire_minutes)
    payload = {"sub": str(user_id), "exp": expires_at}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> int:
    """Returns the user id encoded in `token`. Raises `jwt.PyJWTError` on any
    invalid/expired/malformed token — callers translate that to a 401."""
    settings = get_auth_settings()
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    return int(payload["sub"])
