"""Optional OpenID Connect settings for the monitor gateway."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from boxmot.utils.config import ConfigurationError


def validate_oidc_url(value: str, *, origin: bool = False, allow_http: bool = True, allow_query: bool = False) -> str:
    """Require credential-free HTTPS URLs, allowing HTTP only on explicit loopback hosts."""
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        loopback = host.lower() == "localhost"
        if host and not loopback:
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
        valid = (
            bool(host)
            and len(value) <= 2048
            and "\\" not in value
            and (parts.scheme == "https" or (allow_http and parts.scheme == "http" and loopback))
            and parts.username is None
            and parts.password is None
            and (allow_query or not parts.query)
            and not parts.fragment
            and not any(ord(character) <= 32 or ord(character) == 127 for character in value)
            and (parts.port is None or 1 <= parts.port <= 65535)
            and (not origin or parts.path in ("", "/"))
        )
    except (ValueError, TypeError, AttributeError):
        valid = False
    if not valid:
        raise ConfigurationError(
            "OIDC URLs require credential-free HTTPS (HTTP is allowed only on loopback); "
            "public_url must be an origin without a path."
        )
    if not origin:
        return value
    host = f"[{host}]" if ":" in host else host.lower()
    port = parts.port
    suffix = f":{port}" if port is not None and port != (443 if parts.scheme == "https" else 80) else ""
    return f"{parts.scheme}://{host}{suffix}"


@dataclass(frozen=True, slots=True)
class OIDCConfig:
    """An explicit switch keeps installations open until their provider is configured."""

    enabled: bool = False
    issuer_url: str = ""
    client_id: str = ""
    public_url: str = ""
    client_secret_env: str = "BOXMOT_OIDC_CLIENT_SECRET"
    session_ttl_s: int = 28800

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("oidc.enabled must be a boolean.")
        if (
            not isinstance(self.client_id, str)
            or len(self.client_id) > 512
            or any(ord(character) < 32 or ord(character) == 127 for character in self.client_id)
        ):
            raise ConfigurationError("oidc.client_id must be a string of at most 512 characters.")
        if not isinstance(self.client_secret_env, str) or not re.fullmatch(
            r"[A-Z_][A-Z0-9_]{0,127}", self.client_secret_env
        ):
            raise ConfigurationError("oidc.client_secret_env must name an environment variable.")
        if type(self.session_ttl_s) is not int or not 60 <= self.session_ttl_s <= 86400:
            raise ConfigurationError("oidc.session_ttl_s must be an integer between 60 and 86400.")
        for field in ("issuer_url", "public_url"):
            value = getattr(self, field)
            if not isinstance(value, str):
                raise ConfigurationError(f"oidc.{field} must be a URL string.")
            if value:
                validated = validate_oidc_url(value, origin=field == "public_url")
                object.__setattr__(self, field, validated)
        if self.enabled and not all((self.issuer_url, self.client_id.strip(), self.public_url)):
            raise ConfigurationError("Enabled OIDC requires issuer_url, client_id and public_url.")
