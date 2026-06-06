"""Authentication primitives: password hashing + JWT access tokens.

Passwords are hashed with PBKDF2-HMAC-SHA256 from the standard library (no extra
dependency); access tokens are signed JWTs (PyJWT, HS256). The signing secret and
token lifetime come from config (env-backed).

PBKDF2 = Password-Based Key Derivation Function 2

_PBKDF2_ITERATIONS = 200_000
Input Password -> Hash -> Hash -> Hash -> 200,000 times -> Final Hash
"""
import base64
import hashlib
import hmac
import os

import jwt

from call_insights.core.config import JWT_EXPIRE_MINUTES, JWT_SECRET

_PBKDF2_ITERATIONS = 200_000
_ALGO = "HS256"

def hash_password(password: str) -> str:
    """Hash a plaintext password into a self-describing, salted PBKDF2 string."""
    # random salt, so that same passwords result in different hash
    salt = os.urandom(16)
    
    # derived key => dk = b'\x9d\x12...'
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    
    # stored value in db "pbkdf2_sha256$200000$qR2KfB9mT3qN1L8sYw==$5UoL6Qx1B5JjY9A0..." i.e Algorithm$Iterations$Salt$Hash where '$' is seperator
    return "pbkdf2_sha256${}${}${}".format(
        _PBKDF2_ITERATIONS,
        base64.b64encode(salt).decode(),
        base64.b64encode(dk).decode(),
    )

def verify_password(password: str, encoded: str) -> bool:
    """Constant-time check of a plaintext password against a stored hash."""
    try:
        # extract saved values
        _, iterations, salt_b64, hash_b64 = encoded.split("$")
        
        # decode Base64 -> Back to raw bytes.
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
        
        # Recompute Hash
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(iterations))
        
        # compare digest
        return hmac.compare_digest(dk, expected)
    except (ValueError, TypeError):
        return False

def create_access_token(claims: dict, *, now_ts: int) -> str:
    """Sign a JWT carrying the given claims plus an expiry `exp` (now + lifetime).

    `now_ts` is a Unix timestamp passed in by the caller (keeps this function
    pure/testable and side-effect free).
    """
    payload = dict(claims)
    payload["iat"] = now_ts
    payload["exp"] = now_ts + JWT_EXPIRE_MINUTES * 60
    return jwt.encode(payload, JWT_SECRET, algorithm=_ALGO)

def decode_access_token(token: str) -> dict | None:
    """Verify + decode a JWT. Returns the claims, or None if invalid/expired."""
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[_ALGO])
    except jwt.PyJWTError:
        return None
