"""Optional browser OIDC login with bounded, server-side sessions and CSRF protection."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.config.oidc import OIDCConfig, validate_oidc_url

_ALGORITHMS = frozenset({"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512"})
_LOGIN_TTL = 300
_MAX_PENDING = 256
_MAX_SESSIONS = 4096
_MAX_JSON_BYTES = 1024 * 1024
_FAILURE_LOCATION = "/?auth_error=login_failed"


class AuthenticationError(ValueError):
    """A login could not be verified; details must never enter HTTP responses."""


class _NoRedirect(HTTPRedirectHandler):
    """Do not forward authorization codes or credentials through HTTP redirects."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


@dataclass(frozen=True)
class _PendingLogin:
    browser: str
    verifier: str
    nonce: str
    expires_at: float


@dataclass(frozen=True)
class _Session:
    user: dict[str, str]
    csrf_token: str
    expires_at: float


class OIDCAuth:
    """Validate the provider at startup and keep tokens outside the browser."""

    def __init__(self, config: OIDCConfig | None = None) -> None:
        self.config = config or OIDCConfig()
        self.enabled = self.config.enabled
        self._lock = threading.Lock()
        self._keys_lock = threading.Lock()
        self._pending: dict[str, _PendingLogin] = {}
        self._sessions: dict[str, _Session] = {}
        self._secure = self.config.public_url.startswith("https://")
        prefix = "__Host-" if self._secure else ""
        self._session_cookie = f"{prefix}boxmot_session"
        self._login_cookie = f"{prefix}boxmot_login"
        self._metadata: dict[str, Any] = {}
        self._jwks: dict[str, Any] = {}
        self._keys_at = 0.0
        self._client_secret = ""
        self._auth_method = "none"
        if not self.enabled:
            return
        self._client_secret = os.environ.get(self.config.client_secret_env, "")
        if not self._client_secret:
            raise ConfigurationError(f"Set {self.config.client_secret_env} for the configured OIDC web client.")
        try:
            self._metadata = self._fetch_json(self.config.issuer_url.rstrip("/") + "/.well-known/openid-configuration")
            self._validate_metadata()
            methods = self._metadata.get("token_endpoint_auth_methods_supported", ["client_secret_basic"])
            self._auth_method = next(
                (method for method in ("client_secret_basic", "client_secret_post") if method in methods), ""
            )
            if not self._auth_method:
                raise AuthenticationError("Unsupported client authentication.")
            self._refresh_keys()
        except ConfigurationError:
            raise
        except Exception:
            raise ConfigurationError("OIDC provider discovery or signing keys could not be validated.") from None

    @property
    def callback_url(self) -> str:
        """Use the configured external origin, never untrusted forwarded headers."""
        return self.config.public_url + "/auth/callback"

    def _fetch_json(
        self, url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Read bounded provider JSON over verified TLS without redirects or ambient proxies."""
        request = Request(url, data=data, headers={"Accept": "application/json", **(headers or {})})
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=5) as response:
            if response.status != 200:
                raise AuthenticationError("Provider request failed.")
            raw = response.read(_MAX_JSON_BYTES + 1)
        if len(raw) > _MAX_JSON_BYTES:
            raise AuthenticationError("Provider response exceeds limit.")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise AuthenticationError("Invalid provider response.")
        return result

    def _validate_metadata(self) -> None:
        """Bind discovery to the configured issuer and explicit supported protocol choices."""
        if self._metadata.get("issuer") != self.config.issuer_url:
            raise AuthenticationError("Issuer mismatch.")
        for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            value = self._metadata.get(field)
            if not isinstance(value, str):
                raise AuthenticationError("Missing provider endpoint.")
            validate_oidc_url(value, allow_http=self.config.issuer_url.startswith("http://"), allow_query=True)
            if field == "authorization_endpoint":
                query = parse_qs(urlsplit(value).query, keep_blank_values=True, max_num_fields=64)
                if set(query) & {
                    "response_type",
                    "client_id",
                    "redirect_uri",
                    "scope",
                    "state",
                    "nonce",
                    "code_challenge",
                    "code_challenge_method",
                }:
                    raise AuthenticationError("Authorization endpoint overrides login parameters.")
        algorithms = self._metadata.get("id_token_signing_alg_values_supported")
        if not isinstance(algorithms, list) or not any(
            algorithm in _ALGORITHMS for algorithm in algorithms if isinstance(algorithm, str)
        ):
            raise AuthenticationError("No supported signing algorithm.")
        response_types = self._metadata.get("response_types_supported", [])
        if not isinstance(response_types, list) or "code" not in response_types:
            raise AuthenticationError("Authorization code flow is required.")
        pkce = self._metadata.get("code_challenge_methods_supported")
        if pkce is not None and (not isinstance(pkce, list) or "S256" not in pkce):
            raise AuthenticationError("PKCE S256 is required.")
        methods = self._metadata.get("token_endpoint_auth_methods_supported", ["client_secret_basic"])
        if not isinstance(methods, list) or any(not isinstance(method, str) for method in methods):
            raise AuthenticationError("Invalid client authentication methods.")

    def _refresh_keys(self) -> None:
        """Replace cached provider keys only after a bounded and valid JWKS response."""
        result = self._fetch_json(self._metadata["jwks_uri"])
        keys = result.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= 64 or any(not isinstance(key, dict) for key in keys):
            raise AuthenticationError("Invalid signing keys.")
        self._jwks = result
        self._keys_at = time.time()

    def _signing_key(self, token: str) -> tuple[Any, str]:
        """Select an asymmetric signing key, refreshing boundedly for normal key rotation."""
        import jwt

        header = jwt.get_unverified_header(token)
        algorithm, key_id = header.get("alg"), header.get("kid")
        if algorithm not in _ALGORITHMS or algorithm not in self._metadata["id_token_signing_alg_values_supported"]:
            raise AuthenticationError("Unsupported signing algorithm.")
        if key_id is not None and not isinstance(key_id, str):
            raise AuthenticationError("Invalid signing key identifier.")

        def candidates() -> list[dict[str, Any]]:
            return [
                key
                for key in self._jwks["keys"]
                if (key_id is None or key.get("kid") == key_id)
                and key.get("kty") in {"RSA", "EC"}
                and key.get("use", "sig") == "sig"
                and key.get("alg", algorithm) == algorithm
                and ("key_ops" not in key or (isinstance(key["key_ops"], list) and "verify" in key["key_ops"]))
            ]

        with self._keys_lock:
            matches = candidates()
            age = time.time() - self._keys_at
            if age > 300 or (not matches and age >= 5):
                self._refresh_keys()
                matches = candidates()
            if len(matches) != 1:
                raise AuthenticationError("Signing key is unavailable or ambiguous.")
            key = jwt.PyJWK.from_dict(matches[0], algorithm=algorithm)
        return key.key, algorithm

    def _validate_token(self, token: str, nonce: str, access_token: Any = None) -> dict[str, Any]:
        """Validate signatures and all identity-binding claims before creating a session."""
        import jwt

        if not isinstance(token, str) or not 1 <= len(token) <= 65536:
            raise AuthenticationError("Missing or oversized identity token.")
        key, algorithm = self._signing_key(token)
        claims = jwt.decode(
            token,
            key,
            algorithms=[algorithm],
            audience=self.config.client_id,
            issuer=self.config.issuer_url,
            options={"require": ["iss", "aud", "exp", "iat", "sub", "nonce"]},
        )
        if not isinstance(claims["sub"], str) or not claims["sub"]:
            raise AuthenticationError("Invalid subject.")
        for field in ("iat", "exp"):
            value = claims[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise AuthenticationError("Invalid token time.")
        token_nonce = claims["nonce"]
        if not isinstance(token_nonce, str) or not hmac.compare_digest(token_nonce.encode(), nonce.encode()):
            raise AuthenticationError("Nonce mismatch.")
        audience = claims["aud"]
        if (isinstance(audience, list) and len(audience) > 1 and "azp" not in claims) or (
            "azp" in claims and claims["azp"] != self.config.client_id
        ):
            raise AuthenticationError("Authorized party mismatch.")
        if "at_hash" in claims:
            if not isinstance(access_token, str) or not 1 <= len(access_token) <= 65536:
                raise AuthenticationError("Missing access token for hash verification.")
            digest = hashlib.new("sha" + algorithm[-3:], access_token.encode()).digest()
            expected = base64.urlsafe_b64encode(digest[: len(digest) // 2]).rstrip(b"=")
            actual = claims["at_hash"]
            if not isinstance(actual, str) or not hmac.compare_digest(expected, actual.encode()):
                raise AuthenticationError("Access token hash mismatch.")
        return claims

    def _prune(self) -> None:
        """Expire bounded state while the caller owns the session lock."""
        now = time.time()
        self._pending = {key: value for key, value in self._pending.items() if value.expires_at > now}
        self._sessions = {key: value for key, value in self._sessions.items() if value.expires_at > now}

    @staticmethod
    def _cookie_value(raw: str, name: str) -> str:
        """Ignore malformed or oversized browser cookies without leaking parser errors."""
        if not isinstance(raw, str) or len(raw) > 8192:
            return ""
        try:
            cookies: SimpleCookie[str] = SimpleCookie()
            cookies.load(raw)
            return cookies[name].value if name in cookies else ""
        except CookieError:
            return ""

    def _cookie(self, name: str, value: str, *, max_age: int) -> str:
        """Emit host-only cookies; HTTPS additionally uses the __Host- prefix."""
        cookie: SimpleCookie[str] = SimpleCookie()
        cookie[name] = value
        cookie[name]["path"] = "/"
        cookie[name]["httponly"] = True
        cookie[name]["samesite"] = "Lax"
        cookie[name]["max-age"] = max_age
        if self._secure:
            cookie[name]["secure"] = True
        return cookie.output(header="").strip()

    def begin_login(self, cookie_header: str = "") -> tuple[str, list[tuple[str, str]]]:
        """Start one browser-bound authorization-code flow with PKCE and a nonce."""
        if not self.enabled:
            return "/", []
        browser, state, verifier, nonce = (secrets.token_urlsafe(32) for _ in range(4))
        with self._lock:
            self._prune()
            previous = self._cookie_value(cookie_header, self._login_cookie)
            if previous:
                self._pending = {key: value for key, value in self._pending.items() if value.browser != previous}
            if len(self._pending) >= _MAX_PENDING:
                raise AuthenticationError("Login capacity reached.")
            self._pending[state] = _PendingLogin(browser, verifier, nonce, time.time() + _LOGIN_TTL)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self.config.client_id,
                "redirect_uri": self.callback_url,
                "scope": "openid profile email",
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        endpoint = self._metadata["authorization_endpoint"]
        return endpoint + ("&" if urlsplit(endpoint).query else "?") + query, [
            ("Set-Cookie", self._cookie(self._login_cookie, browser, max_age=_LOGIN_TTL))
        ]

    def complete_login(self, path: str, cookie_header: str) -> tuple[str, list[tuple[str, str]]]:
        """Consume state once and exchange the code; failures always receive a generic redirect."""
        headers = [("Set-Cookie", self._cookie(self._login_cookie, "", max_age=0))]
        if not self.enabled:
            return "/", headers
        try:
            if len(path) > 8192:
                raise AuthenticationError("Callback exceeds limit.")
            query = parse_qs(urlsplit(path).query, keep_blank_values=True, max_num_fields=16)
            if any(len(values) != 1 for values in query.values()):
                raise AuthenticationError("Repeated callback parameters.")
            state = query.get("state", [""])[0]
            browser = self._cookie_value(cookie_header, self._login_cookie)
            with self._lock:
                self._prune()
                pending = self._pending.get(state)
                if pending is None or not browser or not hmac.compare_digest(pending.browser, browser):
                    raise AuthenticationError("Invalid browser or state.")
                del self._pending[state]
            if "error" in query or not query.get("code", [""])[0]:
                raise AuthenticationError("Provider rejected authorization.")
            if "iss" in query and query["iss"][0] != self.config.issuer_url:
                raise AuthenticationError("Authorization response issuer mismatch.")
            payload = {
                "grant_type": "authorization_code",
                "code": query["code"][0],
                "redirect_uri": self.callback_url,
                "client_id": self.config.client_id,
                "code_verifier": pending.verifier,
            }
            request_headers = {"Content-Type": "application/x-www-form-urlencoded"}
            if self._auth_method == "client_secret_basic":
                credential = f"{quote_plus(self.config.client_id, safe='')}:{quote_plus(self._client_secret, safe='')}"
                request_headers["Authorization"] = "Basic " + base64.b64encode(credential.encode()).decode()
            elif self._auth_method == "client_secret_post":
                payload["client_secret"] = self._client_secret
            token_response = self._fetch_json(
                self._metadata["token_endpoint"], data=urlencode(payload).encode(), headers=request_headers
            )
            claims = self._validate_token(
                token_response.get("id_token"), pending.nonce, token_response.get("access_token")
            )
            name = next(
                (
                    claims.get(field)
                    for field in ("name", "preferred_username", "email", "sub")
                    if isinstance(claims.get(field), str) and claims[field]
                ),
                claims["sub"],
            )
            user = {"name": name[:256]}
            if isinstance(claims.get("email"), str):
                user["email"] = claims["email"][:256]
            expires_at = min(time.time() + self.config.session_ttl_s, claims["exp"])
            identity = secrets.token_urlsafe(32)
            with self._lock:
                self._prune()
                if len(self._sessions) >= _MAX_SESSIONS:
                    raise AuthenticationError("Session capacity reached.")
                previous = self._cookie_value(cookie_header, self._session_cookie)
                self._sessions.pop(previous, None)
                self._sessions[identity] = _Session(user, secrets.token_urlsafe(32), expires_at)
            headers.append(
                (
                    "Set-Cookie",
                    self._cookie(self._session_cookie, identity, max_age=max(0, int(expires_at - time.time()))),
                )
            )
            return "/", headers
        except Exception:
            return _FAILURE_LOCATION, headers

    def _session(self, cookie_header: str) -> _Session | None:
        """Look up an unexpired opaque session without extending its lifetime."""
        identity = self._cookie_value(cookie_header, self._session_cookie)
        with self._lock:
            self._prune()
            return self._sessions.get(identity)

    def session_info(self, cookie_header: str) -> dict[str, Any]:
        """Expose display identity and a CSRF nonce, never identity or access tokens."""
        session = self._session(cookie_header) if self.enabled else None
        return {
            "enabled": self.enabled,
            "authenticated": session is not None,
            "user": dict(session.user) if session else None,
            "csrf_token": session.csrf_token if session else None,
        }

    def session_binding(self, cookie_header: str) -> tuple[str, float] | None:
        """Return a validated internal owner and deadline for relay sessions, never for HTTP JSON."""
        if not self.enabled:
            return None
        identity = self._cookie_value(cookie_header, self._session_cookie)
        with self._lock:
            self._prune()
            session = self._sessions.get(identity)
            return (identity, session.expires_at) if session else None

    def is_session_active(self, owner: str) -> bool:
        """Let the relay reject sessions revoked while a signaling request was in flight."""
        with self._lock:
            self._prune()
            return self.enabled and owner in self._sessions

    def authorize(self, cookie_header: str, *, method: str, csrf_token: str = "", origin: str | None = None) -> int:
        """Return 401 for missing login and 403 for untrusted writes; zero permits access."""
        if not self.enabled:
            return 0
        session = self._session(cookie_header)
        if session is None:
            return 401
        if method not in {"GET", "HEAD", "OPTIONS"}:
            if not csrf_token or not hmac.compare_digest(session.csrf_token.encode(), csrf_token.encode()):
                return 403
            if origin is not None and origin != self.config.public_url:
                return 403
        return 0

    def logout(self, cookie_header: str) -> list[tuple[str, str]]:
        """Revoke the local session; the identity provider's own login remains separate."""
        identity = self._cookie_value(cookie_header, self._session_cookie)
        with self._lock:
            self._sessions.pop(identity, None)
        return [("Set-Cookie", self._cookie(self._session_cookie, "", max_age=0))]

    def close(self) -> None:
        """Discard all local logins and credentials when the gateway stops."""
        with self._lock:
            self._pending.clear()
            self._sessions.clear()
            self._client_secret = ""
