"""Authentication, password hashing (Argon2id), and JWT authorization helpers."""

import os
import re
import secrets
import logging
from datetime import datetime, timedelta, timezone
from functools import wraps

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from flask import current_app, g, jsonify, request

from models import User, db

logger = logging.getLogger(__name__)

_password_hasher = PasswordHasher()
_ephemeral_fallback_secret = None

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_.-]{3,80}$")
VALID_ROLES = {"User", "Admin"}


def get_jwt_secret() -> str:
    """Return JWT signing key from app config or environment without hardcoding."""
    global _ephemeral_fallback_secret
    secret = current_app.config.get("JWT_SECRET_KEY") or os.environ.get("JWT_SECRET_KEY")
    if secret and secret != "replace-with-a-strong-random-secret-key":
        return secret

    if os.environ.get("FLASK_ENV") == "production":
        raise RuntimeError("JWT_SECRET_KEY environment variable must be set in production.")

    if _ephemeral_fallback_secret is None:
        logger.warning(
            "JWT_SECRET_KEY is not configured; generating an ephemeral per-process secret for local development."
        )
        _ephemeral_fallback_secret = secrets.token_urlsafe(64)
    return _ephemeral_fallback_secret


def get_jwt_expiry_minutes() -> int:
    """Return configured access token TTL in minutes."""
    raw = current_app.config.get("JWT_ACCESS_EXPIRES_MINUTES") or os.environ.get("JWT_ACCESS_EXPIRES_MINUTES", "60")
    try:
        minutes = int(raw)
        return max(1, minutes)
    except (TypeError, ValueError):
        return 60


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> tuple[bool, bool]:
    """Verify plaintext password against stored Argon2id hash.

    Returns (is_valid, needs_rehash).
    """
    if not password_hash or not password:
        return False, False
    try:
        _password_hasher.verify(password_hash, password)
        needs_rehash = _password_hasher.check_needs_rehash(password_hash)
        return True, needs_rehash
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False, False


def normalize_and_validate_email(email: str | None) -> tuple[str | None, str | None]:
    """Validate and normalize an email address. Returns (normalized_email, error)."""
    if email is None or str(email).strip() == "":
        return None, None
    cleaned = str(email).strip().lower()
    if len(cleaned) > 120 or not EMAIL_REGEX.match(cleaned):
        return None, "Invalid email address format."
    return cleaned, None


def normalize_and_validate_username(username: str | None) -> tuple[str | None, str | None]:
    """Validate and normalize a username. Returns (cleaned_username, error)."""
    if username is None or str(username).strip() == "":
        return None, None
    cleaned = str(username).strip()
    if not USERNAME_REGEX.match(cleaned):
        return None, "Username must be 3-80 characters and contain only letters, numbers, '.', '_', or '-'."
    return cleaned, None


def validate_password_strength(password: str | None) -> str | None:
    """Enforce baseline password policy for registration and password setup."""
    if not isinstance(password, str) or len(password) < 8:
        return "Password must be at least 8 characters long."
    if len(password) > 128:
        return "Password must not exceed 128 characters."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return "Password must contain at least one letter and one number."
    return None


def create_access_token(user: User, expires_minutes: int | None = None) -> tuple[str, int]:
    """Generate a signed HS256 JWT access token for the given user."""
    ttl_minutes = expires_minutes if expires_minutes is not None else get_jwt_expiry_minutes()
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=ttl_minutes)
    payload = {
        "sub": str(user.id),
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": secrets.token_hex(16),
        "type": "access",
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm="HS256")
    return token, ttl_minutes * 60


def decode_access_token(token: str) -> dict:
    """Decode and validate an HS256 JWT access token."""
    payload = jwt.decode(
        token,
        get_jwt_secret(),
        algorithms=["HS256"],
        options={"require": ["exp", "iat", "sub", "type"]},
    )
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("Invalid token type.")
    return payload


def extract_bearer_token() -> tuple[str | None, str | None]:
    """Extract JWT from Authorization: Bearer <token> header."""
    auth_header = request.headers.get("Authorization", "").strip()
    if not auth_header:
        return None, "Missing Authorization header."
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        return None, "Authorization header must follow 'Bearer <token>' format."
    return parts[1], None


def jwt_required(fn):
    """Protect a route with Bearer JWT authentication and active-user verification."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        token, err = extract_bearer_token()
        if err:
            return jsonify({"success": False, "error": err, "code": "missing_token"}), 401

        try:
            payload = decode_access_token(token)
        except jwt.ExpiredSignatureError:
            return jsonify({"success": False, "error": "Authentication token has expired.", "code": "token_expired"}), 401
        except jwt.InvalidTokenError:
            return jsonify({"success": False, "error": "Invalid authentication token.", "code": "invalid_token"}), 401

        try:
            user_id = int(payload["sub"])
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Invalid token subject.", "code": "invalid_token"}), 401

        user = db.session.get(User, user_id)
        if not user:
            return jsonify({"success": False, "error": "Authenticated user no longer exists.", "code": "user_not_found"}), 401
        if not user.is_active:
            return jsonify({"success": False, "error": "User account is inactive.", "code": "account_inactive"}), 401

        g.current_user = user
        g.jwt_payload = payload
        return fn(*args, **kwargs)

    return wrapper


def roles_required(*allowed_roles: str):
    """Restrict an already @jwt_required route to specific roles."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = getattr(g, "current_user", None)
            if not user:
                return jsonify({"success": False, "error": "Authentication required.", "code": "missing_token"}), 401
            if user.role not in allowed_roles:
                return jsonify({"success": False, "error": "Insufficient permissions for this resource.", "code": "forbidden"}), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def authorize_user_access(target_user_id: int):
    """Ensure authenticated user owns target_user_id or holds Admin role."""
    user = getattr(g, "current_user", None)
    if not user:
        return jsonify({"success": False, "error": "Authentication required.", "code": "missing_token"}), 401
    if user.role == "Admin" or user.id == target_user_id:
        return None
    return jsonify({"success": False, "error": "Access denied for requested user resource.", "code": "forbidden"}), 403
