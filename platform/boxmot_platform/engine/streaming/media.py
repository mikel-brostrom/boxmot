"""Trusted relay configuration and lease-scoped camera source registration."""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.config.live import MediaConfig


class NoRedirect(HTTPRedirectHandler):
    """Never send relay credentials to a redirected destination."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def media_token(variable: str) -> str:
    """Read a bounded token without including credentials in diagnostic output."""
    token = os.environ.get(variable, "")
    if not 32 <= len(token) <= 512 or any(not 33 <= ord(char) <= 126 for char in token):
        raise ConfigurationError("A media token of 32–512 printable ASCII characters is required.")
    return token


def authorization(token: str) -> str:
    """Authenticate a private relay client using its dedicated service account."""
    return "Basic " + base64.b64encode(f"boxmot:{token}".encode()).decode()


class MediaSource:
    """Register a source after taking camera ownership and reuse one relay input."""

    def __init__(
        self, config: MediaConfig, camera_id: str, source: str, lease: Any,
        *, transaction: Callable[[], AbstractContextManager[Any]],
    ) -> None:
        if not config.api_url or not config.rtsp_url:
            raise ConfigurationError("Media workers require api_url and rtsp_url.")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,19}", camera_id):
            raise ConfigurationError("Media camera IDs must be DNS labels of at most 20 characters.")
        if urlsplit(source).scheme not in ("rtsp", "rtsps"):
            raise ConfigurationError("The media relay requires an RTSP camera source.")
        self.config, self.camera_id, self.source, self.lease = config, camera_id, source, lease
        self._transaction = transaction
        self._token = media_token(config.token_env)
        self._opener = build_opener(ProxyHandler({}), NoRedirect())
        self._registered = False

    def _request(self, method: str, operation: str, payload: dict[str, Any] | None = None) -> None:
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(
            f"{self.config.api_url.rstrip('/')}/v3/config/paths/{operation}/{self.camera_id}",
            data=data, method=method,
            headers={"Authorization": authorization(self._token), "Content-Type": "application/json"},
        )
        with self._opener.open(request, timeout=3) as response:
            response.read(1024)

    def prepare(self) -> str:
        """Restore registration after relay restarts; return an authenticated local URL."""
        self.lease.check()
        payload = {"source": self.source, "sourceOnDemand": True, "rtspTransport": "tcp"}
        try:
            # Serialize external path changes with owner takeover, including
            # lease expiry that the local renewal thread has not observed yet.
            with self._transaction():
                try:
                    self._request("GET", "get")
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
                    self._request("POST", "add", payload)
                else:
                    self._request("PATCH", "patch", payload)
                self.lease.check()
        except Exception:
            raise ConnectionError("Camera media relay is unavailable.") from None
        self._registered = True
        origin = urlsplit(self.config.rtsp_url)
        authority = f"boxmot:{quote(self._token, safe='')}@{origin.netloc}"
        return urlunsplit((origin.scheme, authority, f"/{self.camera_id}", "", ""))

    def close(self) -> None:
        """Remove a path only while its camera lease is still held."""
        if self._registered:
            try:
                with self._transaction():
                    self.lease.check()
                    self._request("DELETE", "delete")
            except Exception:
                pass


def write_relay_config(config: Path, output: Path) -> None:
    """Inject runtime credentials into an owner-readable, ephemeral relay config."""
    import yaml

    settings = yaml.safe_load(config.read_text())
    if not isinstance(settings, dict):
        raise ConfigurationError("Relay base configuration must be a mapping.")
    settings["authMethod"] = "internal"
    settings["authInternalUsers"] = [{
        "user": "boxmot", "pass": media_token("BOXMOT_MEDIA_TOKEN"), "ips": [],
        "permissions": [{"action": "api"}, {"action": "read", "path": ""}],
    }]
    descriptor = os.open(output, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        os.fchmod(handle.fileno(), 0o600)
        yaml.safe_dump(settings, handle, sort_keys=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the private media relay configuration.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    write_relay_config(arguments.config, arguments.output)
