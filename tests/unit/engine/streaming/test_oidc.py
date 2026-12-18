"""Optional OIDC must protect every camera surface without changing open deployments."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import jwt
import pytest
from boxmot_platform.engine.config.oidc import OIDCConfig
from boxmot_platform.engine.monitoring import auth as auth_module
from boxmot_platform.engine.monitoring.auth import OIDCAuth
from boxmot_platform.engine.monitoring.server import create_server
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from boxmot.utils.config import ConfigurationError


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def jwk_for(key, *, kid="primary", algorithm="RS256"):
    algorithm_type = jwt.algorithms.ECAlgorithm if algorithm.startswith("ES") else jwt.algorithms.RSAAlgorithm
    return {**json.loads(algorithm_type.to_jwk(key.public_key())), "kid": kid, "alg": algorithm, "use": "sig"}


def cookies_from(headers):
    values = []
    for name, value in headers:
        if name.lower() == "set-cookie":
            cookie = SimpleCookie()
            cookie.load(value)
            values.extend(f"{key}={item.value}" for key, item in cookie.items() if item.value)
    return "; ".join(values)


class Provider:
    """An identity provider fixture validates PKCE/client binding before issuing signed tokens."""

    def __init__(self, key, issuer="https://identity.example/realm"):
        self.key = key
        self.issuer = issuer
        self.metadata = {
            "issuer": issuer,
            "authorization_endpoint": issuer + "/authorize",
            "token_endpoint": issuer + "/token",
            "jwks_uri": issuer + "/keys",
            "response_types_supported": ["code"],
            "code_challenge_methods_supported": ["S256"],
            "id_token_signing_alg_values_supported": ["RS256", "ES256"],
            "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
        }
        self.keys = {"keys": [jwk_for(key)]}
        self.codes = {}
        self.calls = []
        self.claim_changes = {}
        self.drop_claim = None
        self.token_override = None
        self.access_token = "provider-private-access-token"
        self.key_id = "primary"
        self.algorithm = "RS256"

    def authorize(self, location):
        params = parse_qs(urlsplit(location).query)
        assert params["client_id"] == ["monitor"]
        assert params["response_type"] == ["code"]
        assert params["code_challenge_method"] == ["S256"]
        assert set(params["scope"][0].split()) == {"openid", "profile", "email"}
        code = f"code-{len(self.codes)}-{time.time_ns()}"
        self.codes[code] = params
        return (
            params["redirect_uri"][0]
            + "?"
            + urlencode(
                {
                    "state": params["state"][0],
                    "code": code,
                    "iss": self.issuer,
                }
            )
        )

    def fetch(self, url, *, data=None, headers=None):
        self.calls.append((url, data, headers))
        if url.endswith("/.well-known/openid-configuration"):
            return self.metadata
        if url == self.metadata["jwks_uri"]:
            return self.keys
        assert url == self.metadata["token_endpoint"]
        form = parse_qs(data.decode())
        authorization = (headers or {}).get("Authorization")
        assert authorization == "Basic " + base64.b64encode(b"monitor:server-secret").decode() or (
            form.get("client_secret") == ["server-secret"]
        )
        params = self.codes.pop(form["code"][0])
        assert form["redirect_uri"] == params["redirect_uri"]
        assert form["client_id"] == params["client_id"]
        assert form["grant_type"] == ["authorization_code"]
        digest = hashlib.sha256(form["code_verifier"][0].encode()).digest()
        assert base64.urlsafe_b64encode(digest).rstrip(b"=").decode() == params["code_challenge"][0]
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": "monitor",
            "sub": "subject-123",
            "exp": now + 3600,
            "iat": now,
            "nonce": params["nonce"][0],
            "name": "Camera User",
            "email": "user@example.test",
            **self.claim_changes,
        }
        if self.drop_claim:
            claims.pop(self.drop_claim)
        token = self.token_override
        if token is None:
            token = jwt.encode(claims, self.key, algorithm=self.algorithm, headers={"kid": self.key_id})
        return {"id_token": token, "access_token": self.access_token}


@pytest.fixture
def provider(monkeypatch, signing_key):
    provider = Provider(signing_key)
    monkeypatch.setenv("BOXMOT_OIDC_CLIENT_SECRET", "server-secret")
    monkeypatch.setattr(OIDCAuth, "_fetch_json", lambda _self, *args, **kwargs: provider.fetch(*args, **kwargs))
    return provider


def config(**overrides):
    return OIDCConfig(
        **{
            "enabled": True,
            "issuer_url": "https://identity.example/realm",
            "client_id": "monitor",
            "public_url": "https://cameras.example",
            **overrides,
        }
    )


def log_in(manager, provider, previous=""):
    location, headers = manager.begin_login(previous)
    callback = provider.authorize(location)
    login_cookie = cookies_from(headers)
    result, response_headers = manager.complete_login(callback, "; ".join(filter(None, (previous, login_cookie))))
    return result, cookies_from(response_headers), response_headers


@pytest.mark.parametrize(
    "settings",
    [
        {"enabled": "true"},
        {"enabled": True},
        {"client_id": 42},
        {"client_id": "bad\nclient"},
        {"client_secret_env": "secret-file"},
        {"session_ttl_s": True},
        {"session_ttl_s": 59},
        {"session_ttl_s": 86401},
        {"public_url": "https://app.example/path"},
        {"public_url": "http://app.example"},
        {"issuer_url": "http://identity.example/realm"},
        {"issuer_url": "https://user:password@identity.example"},
        {"issuer_url": "https://identity.example/?query=x"},
        {"issuer_url": "https://identity.example/#fragment"},
        {"issuer_url": "file:///private"},
        {"issuer_url": "https://identity.example:99999"},
        {"issuer_url": "https://identity.example\n"},
        {"issuer_url": "https://identity.example\\private"},
        {"public_url": None},
    ],
)
def test_invalid_oidc_settings_are_rejected(settings):
    with pytest.raises(ConfigurationError):
        OIDCConfig(**settings)


@pytest.mark.parametrize("origin", ["http://localhost:9000", "http://127.0.0.1:9000", "http://[::1]:9000"])
def test_http_is_available_for_explicit_loopback_development(origin):
    assert config(issuer_url=origin + "/realm", public_url=origin).public_url == origin


def test_public_origin_normalizes_browser_default_ports():
    assert config(public_url="https://CAMERAS.example:443/").public_url == "https://cameras.example"


def test_disabled_auth_does_not_read_secrets_or_contact_provider(monkeypatch):
    monkeypatch.delenv("BOXMOT_OIDC_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(OIDCAuth, "_fetch_json", lambda *_args, **_kwargs: pytest.fail("Unexpected discovery"))
    manager = OIDCAuth()
    assert manager.session_info("") == {"enabled": False, "authenticated": False, "user": None, "csrf_token": None}
    assert manager.authorize("", method="POST") == 0
    assert manager.begin_login() == ("/", [])
    manager.close()


def test_missing_secret_fails_before_network_discovery(monkeypatch):
    monkeypatch.delenv("BOXMOT_OIDC_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(OIDCAuth, "_fetch_json", lambda *_args, **_kwargs: pytest.fail("Unexpected discovery"))
    with pytest.raises(ConfigurationError, match="BOXMOT_OIDC_CLIENT_SECRET"):
        OIDCAuth(config())


@pytest.mark.parametrize(
    "field,value",
    [
        ("issuer", "https://wrong.example"),
        ("authorization_endpoint", "http://unsafe.example/auth"),
        ("token_endpoint", "http://127.0.0.1/private"),
        ("jwks_uri", "file:///secret"),
        ("token_endpoint", "https://user:secret@identity.example/token"),
        ("id_token_signing_alg_values_supported", ["none", "HS256"]),
        ("response_types_supported", ["id_token"]),
        ("response_types_supported", "code"),
        ("code_challenge_methods_supported", ["plain"]),
        ("token_endpoint_auth_methods_supported", ["none"]),
    ],
)
def test_invalid_provider_metadata_fails_closed(provider, field, value):
    provider.metadata[field] = value
    with pytest.raises(ConfigurationError):
        OIDCAuth(config())


def test_provider_failure_does_not_expose_transport_credentials(provider, monkeypatch):
    monkeypatch.setattr(
        OIDCAuth,
        "_fetch_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("https://user:provider-secret@identity.example")),
    )
    with pytest.raises(ConfigurationError) as error:
        OIDCAuth(config())
    assert "provider-secret" not in str(error.value)


@pytest.mark.parametrize("auth_methods", [["client_secret_basic"], ["client_secret_post"]])
def test_login_verifies_pkce_and_keeps_tokens_out_of_browser(provider, auth_methods):
    provider.metadata["token_endpoint_auth_methods_supported"] = auth_methods
    manager = OIDCAuth(config())
    location, cookie, headers = log_in(manager, provider)
    assert location == "/"
    session = manager.session_info(cookie)
    assert session["enabled"] and session["authenticated"]
    assert session["user"] == {"name": "Camera User", "email": "user@example.test"}
    assert session["csrf_token"]
    assert "id_token" not in json.dumps(session)
    assert "provider-private" not in str(headers) + json.dumps(session)
    session_cookie = headers[-1][1]
    assert "__Host-boxmot_session=" in session_cookie
    assert all(value in session_cookie for value in ("HttpOnly", "Secure", "SameSite=Lax", "Path=/"))
    assert "Domain=" not in session_cookie
    assert manager.authorize(cookie, method="GET") == 0
    assert manager.authorize("", method="GET") == 401
    assert (
        manager.authorize(cookie, method="POST", csrf_token=session["csrf_token"], origin="https://cameras.example")
        == 0
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("iss", "https://other.example"),
        ("aud", "other-client"),
        ("nonce", "wrong-browser"),
        ("sub", ""),
        ("sub", 12),
        ("exp", 0),
        ("exp", "9999999999"),
        ("iat", 9999999999),
        ("iat", "1"),
        ("iat", True),
        ("azp", "other-client"),
        ("aud", ["monitor", "other-client"]),
        ("at_hash", "wrong-hash"),
    ],
)
def test_invalid_identity_claims_never_create_session(provider, field, value):
    provider.claim_changes[field] = value
    manager = OIDCAuth(config())
    location, cookie, _ = log_in(manager, provider)
    assert location == "/?auth_error=login_failed"
    assert not manager.session_info(cookie)["authenticated"]


@pytest.mark.parametrize("claim", ["iss", "aud", "exp", "iat", "sub", "nonce"])
def test_required_claims_are_enforced(provider, claim):
    provider.drop_claim = claim
    assert log_in(OIDCAuth(config()), provider)[0] == "/?auth_error=login_failed"


def test_multiple_audiences_require_this_client_as_authorized_party(provider):
    provider.claim_changes.update(aud=["monitor", "another-audience"], azp="monitor")
    assert log_in(OIDCAuth(config()), provider)[0] == "/"


def test_access_token_hash_is_verified_when_provided(provider):
    digest = hashlib.sha256(provider.access_token.encode()).digest()
    provider.claim_changes["at_hash"] = base64.urlsafe_b64encode(digest[: len(digest) // 2]).rstrip(b"=").decode()
    assert log_in(OIDCAuth(config()), provider)[0] == "/"
    provider.access_token = None
    assert log_in(OIDCAuth(config()), provider)[0] == "/?auth_error=login_failed"


@pytest.mark.parametrize("algorithm", ["none", "HS256"])
def test_unsigned_and_symmetric_tokens_are_rejected(provider, algorithm):
    provider.token_override = jwt.encode(
        {"sub": "attacker"}, "attacker-secret" * 3 if algorithm == "HS256" else None, algorithm=algorithm
    )
    assert log_in(OIDCAuth(config()), provider)[0] == "/?auth_error=login_failed"


@pytest.mark.parametrize("header", [{"alg": ["RS256"]}, {"alg": "RS256", "kid": ["primary"]}])
def test_malformed_token_headers_are_sanitized(provider, header):
    encoded = base64.urlsafe_b64encode(json.dumps(header).encode()).rstrip(b"=").decode()
    provider.token_override = encoded + ".e30.eA"
    assert log_in(OIDCAuth(config()), provider)[0] == "/?auth_error=login_failed"


def test_ambiguous_signing_keys_are_rejected(provider):
    provider.keys["keys"].append(dict(provider.keys["keys"][0]))
    assert log_in(OIDCAuth(config()), provider)[0] == "/?auth_error=login_failed"


def test_authorization_endpoint_query_is_preserved_without_overriding_login(provider):
    provider.metadata["authorization_endpoint"] += "?tenant=example"
    location, _ = OIDCAuth(config()).begin_login()
    assert parse_qs(urlsplit(location).query)["tenant"] == ["example"]
    provider.metadata["authorization_endpoint"] += "&state="
    with pytest.raises(ConfigurationError):
        OIDCAuth(config())


def test_basic_client_credentials_use_form_encoding(provider, monkeypatch):
    monkeypatch.setenv("BOXMOT_OIDC_CLIENT_SECRET", "secret + value:")
    manager = OIDCAuth(config(client_id="monitor team"))
    location, headers = manager.begin_login()
    params = parse_qs(urlsplit(location).query)

    def exchange(_url, *, data, headers):
        expected = base64.b64encode(b"monitor+team:secret+%2B+value%3A").decode()
        assert headers["Authorization"] == "Basic " + expected
        assert parse_qs(data.decode())["client_id"] == ["monitor team"]
        now = int(time.time())
        return {
            "id_token": jwt.encode(
                {
                    "iss": provider.issuer,
                    "aud": "monitor team",
                    "sub": "user",
                    "iat": now,
                    "exp": now + 60,
                    "nonce": params["nonce"][0],
                },
                provider.key,
                algorithm="RS256",
                headers={"kid": "primary"},
            )
        }

    monkeypatch.setattr(manager, "_fetch_json", exchange)
    assert (
        manager.complete_login(
            "/auth/callback?"
            + urlencode(
                {
                    "state": params["state"][0],
                    "code": "provider-code",
                }
            ),
            cookies_from(headers),
        )[0]
        == "/"
    )


def test_invalid_signature_is_rejected(provider):
    manager = OIDCAuth(config())
    provider.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert log_in(manager, provider)[0] == "/?auth_error=login_failed"


def test_ec_signatures_are_supported(provider):
    provider.key = ec.generate_private_key(ec.SECP256R1())
    provider.algorithm = "ES256"
    provider.keys = {"keys": [jwk_for(provider.key, algorithm="ES256")]}
    assert log_in(OIDCAuth(config()), provider)[0] == "/"


def test_provider_key_rotation_refreshes_without_accepting_unknown_keys(provider, monkeypatch):
    manager = OIDCAuth(config())
    provider.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    provider.key_id = "rotated"
    provider.keys = {"keys": [jwk_for(provider.key, kid="rotated")]}
    manager._keys_at -= 6
    assert log_in(manager, provider)[0] == "/"
    provider.key_id = "unknown"
    before = len(provider.calls)
    assert log_in(manager, provider)[0] == "/?auth_error=login_failed"
    assert len(provider.calls) == before + 1  # Exchange only: unknown keys cannot force rapid JWKS requests.


def test_state_is_browser_bound_and_single_use(provider):
    manager = OIDCAuth(config())
    location, headers = manager.begin_login()
    callback = provider.authorize(location)
    cookie = cookies_from(headers)
    assert manager.complete_login(callback, "boxmot_login=attacker")[0] == "/?auth_error=login_failed"
    assert len(provider.calls) == 2  # No code exchange for a different browser.
    assert manager.complete_login(callback, cookie)[0] == "/"
    assert manager.complete_login(callback, cookie)[0] == "/?auth_error=login_failed"
    assert len(provider.calls) == 3


@pytest.mark.parametrize("mutation", ["duplicate", "issuer", "error", "state"])
def test_invalid_callback_is_sanitized_without_exchanging_code(provider, mutation):
    manager = OIDCAuth(config())
    location, headers = manager.begin_login()
    callback = provider.authorize(location)
    if mutation == "duplicate":
        callback += "&code=another"
    elif mutation == "issuer":
        callback = callback.replace(urlencode({"iss": provider.issuer}), "iss=https%3A%2F%2Fattacker.example")
    elif mutation == "error":
        callback += "&error=access_denied&error_description=private-provider-message"
    else:
        callback = callback.replace("state=", "state=wrong")
    result, _ = manager.complete_login(callback, cookies_from(headers))
    assert result == "/?auth_error=login_failed"
    assert len(provider.calls) == 2


def test_failed_exchange_consumes_state_and_never_leaks_errors(provider, monkeypatch):
    manager = OIDCAuth(config())
    location, headers = manager.begin_login()
    callback = provider.authorize(location)
    monkeypatch.setattr(manager, "_fetch_json", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("secret")))
    assert manager.complete_login(callback, cookies_from(headers))[0] == "/?auth_error=login_failed"
    assert not manager._pending


def test_expired_login_and_sessions_are_rejected(provider, monkeypatch):
    manager = OIDCAuth(config(session_ttl_s=60))
    _, session_cookie, _ = log_in(manager, provider)
    location, headers = manager.begin_login()
    callback = provider.authorize(location)
    future = time.time() + 301
    monkeypatch.setattr(auth_module.time, "time", lambda: future)
    assert manager.authorize(session_cookie, method="GET") == 401
    assert manager.complete_login(callback, cookies_from(headers))[0] == "/?auth_error=login_failed"
    assert not manager._sessions and not manager._pending


def test_session_expiration_is_capped_by_identity_token_and_never_slides(provider, monkeypatch):
    expiry = int(time.time()) + 120
    provider.claim_changes["exp"] = expiry
    manager = OIDCAuth(config(session_ttl_s=3600))
    _, cookie, _ = log_in(manager, provider)
    owner, deadline = manager.session_binding(cookie)
    assert deadline == expiry and manager.is_session_active(owner)
    monkeypatch.setattr(auth_module.time, "time", lambda: expiry - 1)
    assert manager.authorize(cookie, method="GET") == 0
    monkeypatch.setattr(auth_module.time, "time", lambda: expiry)
    assert manager.authorize(cookie, method="GET") == 401
    assert manager.session_binding(cookie) is None
    assert not manager.is_session_active(owner)


@pytest.mark.parametrize("method", ["POST", "DELETE", "PATCH", "PUT"])
def test_every_write_requires_session_csrf_and_configured_origin(provider, method):
    manager = OIDCAuth(config())
    _, cookie, _ = log_in(manager, provider)
    csrf = manager.session_info(cookie)["csrf_token"]
    assert manager.authorize(cookie, method=method) == 403
    assert manager.authorize(cookie, method=method, csrf_token="wrong") == 403
    assert manager.authorize(cookie, method=method, csrf_token=csrf, origin="https://evil.example") == 403
    assert manager.authorize(cookie, method=method, csrf_token=csrf, origin="null") == 403
    assert manager.authorize(cookie, method=method, csrf_token=csrf, origin="https://cameras.example") == 0
    assert manager.authorize(cookie, method=method, csrf_token=csrf) == 0  # Non-browser clients still require CSRF.


def test_logout_close_and_reauthentication_revoke_old_sessions(provider):
    manager = OIDCAuth(config())
    _, old, _ = log_in(manager, provider)
    _, current, _ = log_in(manager, provider, old)
    assert manager.authorize(old, method="GET") == 401
    assert manager.authorize(current, method="GET") == 0
    assert "Max-Age=0" in manager.logout(current)[0][1]
    assert manager.authorize(current, method="GET") == 401
    _, current, _ = log_in(manager, provider)
    manager.close()
    assert manager.authorize(current, method="GET") == 401


def test_login_and_session_capacity_remain_bounded(provider, monkeypatch):
    monkeypatch.setattr(auth_module, "_MAX_PENDING", 1)
    monkeypatch.setattr(auth_module, "_MAX_SESSIONS", 1)
    manager = OIDCAuth(config())
    _, headers = manager.begin_login()
    with pytest.raises(ValueError):
        manager.begin_login()
    # A browser can restart its own abandoned login without consuming another slot.
    manager.begin_login(cookies_from(headers))
    manager.close()
    manager = OIDCAuth(config())
    _, cookie, _ = log_in(manager, provider)
    assert log_in(manager, provider)[0] == "/?auth_error=login_failed"
    assert manager.authorize(cookie, method="GET") == 0


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def request(url, *, method="GET", headers=None, data=None):
    try:
        response = build_opener(_NoRedirect()).open(
            Request(url, data=data, method=method, headers=headers or {}), timeout=5
        )
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read(), list(response.headers.items())


@contextmanager
def running_server(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class Gateway:
    """No database or cameras are involved in gateway authorization boundary tests."""

    _media = None

    def read(self, _path):
        return {"evidence": "private"}

    def registry_request(self, *_args):
        return {"cameras": []}

    def calibration_request(self, *_args):
        return {"groups": []}

    def incident_request(self, *_args):
        return {"events": []}

    def live_frame(self, _path):
        return b"private-camera-frame"

    def live_camera(self, _camera):
        return None


class Media:
    """Record authenticated relay bindings separately from actual relay transport tests."""

    def __init__(self):
        self.created = []
        self.deleted = []
        self.revoked = []

    def set_owner_validator(self, callback):
        self.validator = callback

    def create(self, camera, offer, *, owner, expires_at):
        assert self.validator(owner)
        self.created.append((camera, offer, owner, expires_at))
        return b"v=0\n", "/api/cameras/north/whep/" + "a" * 32

    def delete(self, camera, identity, *, owner):
        assert self.validator(owner)
        self.deleted.append((camera, identity, owner))

    def revoke_owner(self, owner):
        assert not self.validator(owner)
        self.revoked.append(owner)


def test_media_signaling_and_logout_use_validated_session_binding(provider, tmp_path):
    manager = OIDCAuth(config())
    _, cookie, _ = log_in(manager, provider)
    owner, expiry = manager.session_binding(cookie)
    gateway = Gateway()
    gateway._media = Media()
    headers = {
        "Cookie": cookie,
        "X-CSRF-Token": manager.session_info(cookie)["csrf_token"],
        "Origin": "https://cameras.example",
        "Host": "internal-proxy",
        "Content-Type": "application/sdp",
    }
    with running_server(create_server(gateway, "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        assert request(origin + "/api/cameras/north/whep", method="POST", data=b"v=0\n", headers=headers)[0] == 201
        assert gateway._media.created == [("north", b"v=0\n", owner, expiry)]
        assert request(origin + "/api/cameras/north/whep/" + "a" * 32, method="DELETE", headers=headers)[0] == 204
        assert gateway._media.deleted == [("north", "a" * 32, owner)]
        assert request(origin + "/auth/logout", method="POST", headers=headers)[0] == 204
        assert gateway._media.revoked == [owner]


def test_successful_reauthentication_revokes_previous_media_owner(provider, tmp_path):
    manager = OIDCAuth(config())
    _, previous_cookie, _ = log_in(manager, provider)
    owner, _ = manager.session_binding(previous_cookie)
    location, headers = manager.begin_login(previous_cookie)
    callback = urlsplit(provider.authorize(location))
    gateway = Gateway()
    gateway._media = Media()
    with running_server(create_server(gateway, "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        status, _, headers = request(
            origin + callback.path + "?" + callback.query,
            headers={
                "Cookie": previous_cookie + "; " + cookies_from(headers),
            },
        )
        assert status == 303 and dict(headers)["Location"] == "/"
        assert gateway._media.revoked == [owner]


@pytest.mark.parametrize(
    "path",
    [
        "/api/cameras",
        "/api/cameras/north/frame",
        "/api/cameras/north/live",
        "/api/search?q=person",
        "/api/registry/cameras",
        "/api/calibration/status",
        "/api/incidents/events",
        "/api/unknown",
    ],
)
def test_all_gateway_read_surfaces_require_login(provider, tmp_path, path):
    manager = OIDCAuth(config())
    with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        status, body, _ = request(origin + path)
        assert status == 401
        assert json.loads(body) == {"error": "Authentication required"}


@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/registry/cameras", "POST"),
        ("/api/incidents/zones", "POST"),
        ("/api/calibration/groups", "POST"),
        ("/api/cameras/north/whep", "POST"),
        ("/api/cameras/north/whep/" + "a" * 32, "DELETE"),
        ("/auth/logout", "POST"),
    ],
)
def test_all_gateway_writes_require_login_and_csrf(provider, tmp_path, path, method):
    manager = OIDCAuth(config())
    _, cookie, _ = log_in(manager, provider)
    with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        assert request(origin + path, method=method)[0] == 401
        assert request(origin + path, method=method, headers={"Cookie": cookie})[0] == 403


def test_health_shell_and_session_bootstrap_remain_public(provider, tmp_path):
    (tmp_path / "index.html").write_text("app shell")
    manager = OIDCAuth(config())
    with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        assert request(origin + "/")[1] == b"app shell"
        assert request(origin + "/healthz")[0] == 200
        status, body, headers = request(origin + "/api/auth/session")
        assert status == 200
        assert json.loads(body) == {"enabled": True, "authenticated": False, "user": None, "csrf_token": None}
        assert dict(headers)["Cache-Control"] == "no-store"


def test_open_gateway_preserves_data_and_write_access_without_cookies(tmp_path):
    with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path)) as origin:
        assert request(origin + "/api/cameras")[0] == 200
        assert (
            request(
                origin + "/api/incidents/zones",
                method="POST",
                data=b"{}",
                headers={
                    "Content-Type": "application/json",
                },
            )[0]
            == 200
        )
        assert json.loads(request(origin + "/api/auth/session")[1])["enabled"] is False


def test_configured_origin_not_host_or_forwarded_headers_controls_writes(provider, tmp_path):
    manager = OIDCAuth(config())
    _, cookie, _ = log_in(manager, provider)
    headers = {
        "Cookie": cookie,
        "X-CSRF-Token": manager.session_info(cookie)["csrf_token"],
        "Content-Type": "application/json",
    }
    with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
        headers.update({"Host": "proxy-internal:80", "Origin": "https://cameras.example"})
        assert request(origin + "/api/incidents/zones", method="POST", data=b"{}", headers=headers)[0] == 200
        headers.update(
            {"Host": "evil.example", "Origin": "https://evil.example", "X-Forwarded-Host": "cameras.example"}
        )
        assert request(origin + "/api/incidents/zones", method="POST", data=b"{}", headers=headers)[0] == 403


def test_full_http_provider_login_exchange_and_local_logout(signing_key, monkeypatch, tmp_path):
    """Exercise real HTTP discovery, JWKS, PKCE exchange, cookies and protected gateway requests."""
    monkeypatch.setenv("BOXMOT_OIDC_CLIENT_SECRET", "server-secret")
    provider = None

    class IdentityHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/authorize?"):
                self.send_response(303)
                self.send_header("Location", provider.authorize(provider.issuer + self.path))
                self.end_headers()
                return
            self.respond(provider.fetch(provider.issuer + self.path))

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            self.respond(provider.fetch(provider.issuer + self.path, data=data, headers=dict(self.headers)))

        def respond(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with running_server(ThreadingHTTPServer(("127.0.0.1", 0), IdentityHandler)) as issuer:
        provider = Provider(signing_key, issuer)
        manager = OIDCAuth(config(issuer_url=issuer, public_url="http://127.0.0.1:8123"))
        with running_server(create_server(Gateway(), "127.0.0.1", 0, tmp_path, auth=manager)) as origin:
            status, _, headers = request(origin + "/auth/login", headers={"Host": "attacker.example"})
            assert status == 303
            assert (
                "http://127.0.0.1:8123/auth/callback"
                in parse_qs(urlsplit(dict(headers)["Location"]).query)["redirect_uri"]
            )
            login_cookie = cookies_from(headers)
            status, _, provider_headers = request(dict(headers)["Location"])
            assert status == 303
            callback_path = urlsplit(dict(provider_headers)["Location"])
            status, _, headers = request(
                origin + callback_path.path + "?" + callback_path.query, headers={"Cookie": login_cookie}
            )
            assert status == 303 and dict(headers)["Location"] == "/"
            cookie = cookies_from(headers)
            assert all("Secure" not in value for name, value in headers if name == "Set-Cookie")
            status, body, _ = request(origin + "/api/auth/session", headers={"Cookie": cookie})
            session = json.loads(body)
            assert status == 200 and session["authenticated"]
            assert request(origin + "/api/cameras/north/live", headers={"Cookie": cookie})[1] == b"private-camera-frame"
            assert request(origin + "/auth/logout", method="POST", headers={"Cookie": cookie})[0] == 403
            status, _, headers = request(
                origin + "/auth/logout",
                method="POST",
                headers={
                    "Cookie": cookie,
                    "X-CSRF-Token": session["csrf_token"],
                    "Origin": "http://127.0.0.1:8123",
                },
            )
            assert status == 204 and "Max-Age=0" in dict(headers)["Set-Cookie"]
            assert request(origin + "/api/cameras", headers={"Cookie": cookie})[0] == 401


@pytest.mark.parametrize("redirect", [False, True])
def test_provider_transport_rejects_oversized_json_and_redirects(signing_key, monkeypatch, redirect):
    monkeypatch.setenv("BOXMOT_OIDC_CLIENT_SECRET", "server-secret")
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            self.send_response(302 if redirect else 200)
            self.send_header("Location", "/followed")
            self.end_headers()
            if not redirect:
                self.wfile.write(b" " * (auth_module._MAX_JSON_BYTES + 1))

        def log_message(self, *_args):
            pass

    with running_server(ThreadingHTTPServer(("127.0.0.1", 0), Handler)) as origin:
        with pytest.raises(ConfigurationError):
            OIDCAuth(config(issuer_url=origin))
        assert calls == ["/.well-known/openid-configuration"]
