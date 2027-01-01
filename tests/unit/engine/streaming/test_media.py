"""Private relay credentials, registration fencing and WHEP session scoping."""

import base64
import io
import json
import stat
import threading
import time
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import pytest
import yaml
from boxmot_platform.engine.config.live import LiveConfig, MediaConfig
from boxmot_platform.engine.monitoring.live import WhepProxy
from boxmot_platform.engine.streaming.media import MediaSource, authorization, media_token, write_relay_config

from boxmot.utils.config import ConfigurationError

TOKEN = "fixture-credential-with-reserved:@/?#-characters"


class Response(io.BytesIO):
    def __init__(self, body=b"{}", status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}


@pytest.fixture
def relay(monkeypatch):
    monkeypatch.setenv("BOXMOT_MEDIA_TOKEN", TOKEN)
    return MediaConfig(
        enabled=True, api_url="http://media:9997", rtsp_url="rtsp://media:8554", whep_url="http://media:8889"
    )


@pytest.fixture
def fence():
    state = SimpleNamespace(active=False, calls=0)

    @contextmanager
    def transaction():
        assert not state.active
        state.active = True
        state.calls += 1
        try:
            yield
        finally:
            state.active = False

    state.transaction = transaction
    return state


@pytest.mark.parametrize(
    "settings",
    [
        {"enabled": "true"},
        {"api_url": "http://user:password@media"},
        {"rtsp_url": "http://media"},
        {"whep_url": "http://media/path"},
        {"api_url": "http://media?token=hidden"},
        {"whep_url": "http://media#fragment"},
        {"api_url": "http://media:99999"},
        {"token_env": "invalid-name"},
    ],
)
def test_media_origins_are_admin_owned_credential_free_roots(settings):
    with pytest.raises(ConfigurationError):
        MediaConfig(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        {"enabled": 1},
        {"fps": 0},
        {"fps": float("nan")},
        {"fps": 16},
        {"width": 100},
        {"width": True},
        {"max_age_s": -1},
        {"max_age_s": float("inf")},
    ],
)
def test_live_settings_reject_unbounded_or_ambiguous_values(settings):
    with pytest.raises(ConfigurationError):
        LiveConfig(**settings)


@pytest.mark.parametrize("token", ["", "short", "x" * 513, "x" * 32 + "\n", "x" * 32 + " ", "x" * 32 + "é"])
def test_token_validation_does_not_echo_credential(monkeypatch, token):
    monkeypatch.setenv("BOXMOT_MEDIA_TOKEN", token)
    with pytest.raises(ConfigurationError) as error:
        media_token("BOXMOT_MEDIA_TOKEN")
    assert str(error.value) == "A media token of 32–512 printable ASCII characters is required."


def test_relay_config_injects_only_private_service_permissions_and_is_mode_0600(tmp_path, relay):
    source, target = tmp_path / "base.yaml", tmp_path / "private.yaml"
    source.write_text("api: true\nauthInternalUsers:\n- user: any\n  permissions:\n  - action: publish\n")
    target.write_text("old configuration")
    target.chmod(0o644)
    write_relay_config(source, target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    settings = yaml.safe_load(target.read_text())
    assert settings["api"] and settings["authMethod"] == "internal"
    assert settings["authInternalUsers"] == [
        {
            "user": "boxmot",
            "pass": TOKEN,
            "ips": [],
            "permissions": [{"action": "api"}, {"action": "read", "path": ""}],
        }
    ]
    assert TOKEN not in source.read_text()


def test_source_registration_adds_then_patches_and_deletes_under_ownership(relay, fence):
    calls, checks = [], []
    lease = SimpleNamespace(check=lambda: checks.append(True))
    source = MediaSource(
        relay, "cam-1", "rtsp://camera-user:camera-secret@camera/live", lease, transaction=fence.transaction
    )

    def open_request(request, timeout):
        calls.append(request)
        assert fence.active
        assert timeout == 3
        assert request.get_header("Authorization") == authorization(TOKEN)
        if len(calls) == 1:
            raise HTTPError(request.full_url, 404, "not found", {}, io.BytesIO())
        return Response()

    source._opener = SimpleNamespace(open=open_request)
    capture_url = source.prepare()
    parts = urlsplit(capture_url)
    assert parts.hostname == "media" and parts.port == 8554 and parts.path == "/cam-1"
    assert parts.username == "boxmot" and unquote(parts.password) == TOKEN
    assert json.loads(calls[1].data) == {
        "source": "rtsp://camera-user:camera-secret@camera/live",
        "sourceOnDemand": True,
        "rtspTransport": "tcp",
    }
    source.prepare()
    source.close()
    assert [item.method for item in calls] == ["GET", "POST", "GET", "PATCH", "DELETE"]
    assert [urlsplit(item.full_url).path for item in calls] == [
        "/v3/config/paths/get/cam-1",
        "/v3/config/paths/add/cam-1",
        "/v3/config/paths/get/cam-1",
        "/v3/config/paths/patch/cam-1",
        "/v3/config/paths/delete/cam-1",
    ]
    assert len(checks) == 5
    assert fence.calls == 3 and not fence.active


def test_source_never_deletes_registration_after_losing_camera_lease(relay, fence):
    owned, calls = [True], []

    def check():
        if not owned[0]:
            raise RuntimeError("ownership lost")

    source = MediaSource(
        relay, "cam-1", "rtsp://camera/live", SimpleNamespace(check=check), transaction=fence.transaction
    )
    source._opener = SimpleNamespace(open=lambda request, **_kwargs: calls.append(request) or Response())
    source.prepare()
    owned[0] = False
    source.close()
    assert [request.method for request in calls] == ["GET", "PATCH"]


@pytest.mark.parametrize("camera", ["../camera", "cam/other", "cam?query", "UpperCase", "x" * 21])
def test_source_rejects_camera_path_injection(relay, camera, fence):
    with pytest.raises(ConfigurationError):
        MediaSource(
            relay, camera, "rtsp://camera/live", SimpleNamespace(check=lambda: None), transaction=fence.transaction
        )


def test_source_errors_redact_upstream_credentials(relay, fence):
    source = MediaSource(
        relay,
        "cam-1",
        "rtsp://private:camera-secret@camera/live",
        SimpleNamespace(check=lambda: None),
        transaction=fence.transaction,
    )

    def fail(*_args, **_kwargs):
        assert fence.active
        raise RuntimeError(f"failure: {TOKEN} camera-secret")

    source._opener = SimpleNamespace(open=fail)
    with pytest.raises(ConnectionError) as error:
        source.prepare()
    assert str(error.value) == "Camera media relay is unavailable."
    assert error.value.__suppress_context__


def test_whep_session_location_is_private_and_camera_scoped(relay):
    proxy = WhepProxy(relay)
    requests = []

    def open_request(request, timeout):
        requests.append(request)
        assert timeout == 5
        assert request.get_header("Authorization") == authorization(TOKEN)
        assert base64.b64decode(request.get_header("Authorization").split()[1]).decode() == f"boxmot:{TOKEN}"
        if request.method == "POST":
            assert request.data == b"v=0\r\nfixture offer"
            return Response(b"v=0\r\nfixture answer", 201, {"Location": "/cam-1/whep/upstream-secret"})
        return Response(b"", 204)

    proxy._opener = SimpleNamespace(open=open_request)
    answer, location = proxy.create("cam-1", b"v=0\r\nfixture offer")
    assert answer == b"v=0\r\nfixture answer"
    assert location.startswith("/api/cameras/cam-1/whep/")
    assert "upstream-secret" not in location and TOKEN not in location
    identity = location.rsplit("/", 1)[1]
    with pytest.raises(KeyError):
        proxy.delete("cam-2", identity)
    assert len(requests) == 1
    proxy.delete("cam-1", identity)
    assert requests[1].full_url == "http://media:8889/cam-1/whep/upstream-secret"
    assert requests[1].method == "DELETE"
    with pytest.raises(KeyError):
        proxy.delete("cam-1", identity)


@pytest.mark.parametrize(
    "location",
    [
        "http://evil/cam-1/whep/id",
        "//evil/cam-1/whep/id",
        "/cam-2/whep/id",
        "/cam-1/whep/id?token=bad",
        "/cam-1/whep/id#fragment",
        "/cam-1/whep/../id",
        "",
        "/cam-1/whep/id/more",
    ],
)
def test_whep_rejects_untrusted_or_cross_camera_session_locations(relay, location):
    proxy = WhepProxy(relay)
    proxy._opener = SimpleNamespace(open=lambda *_args, **_kwargs: Response(b"v=0\r\n", 201, {"Location": location}))
    with pytest.raises(ConnectionError) as error:
        proxy.create("cam-1", b"v=0\r\n")
    assert str(error.value) == "Camera live video is unavailable."
    assert not proxy._sessions and proxy._pending == 0


def test_whep_has_bounded_response_and_session_capacity(relay):
    proxy = WhepProxy(relay)
    proxy._opener = SimpleNamespace(open=lambda *_args, **_kwargs: Response(b"v=0" + b"x" * (128 * 1024), 201))
    with pytest.raises(ConnectionError):
        proxy.create("cam-1", b"v=0\r\n")
    assert proxy._pending == 0 and not proxy._sessions
    proxy._opener = SimpleNamespace(
        open=lambda *_args, **_kwargs: Response(b"v=0\r\n", 201, {"Location": "/cam-1/whep/id"})
    )
    for _index in range(256):
        proxy.create("cam-1", b"v=0\r\n")
    with pytest.raises(ConnectionError, match="capacity"):
        proxy.create("cam-1", b"v=0\r\n")
    assert len(proxy._sessions) == 256 and proxy._pending == 0


@pytest.fixture
def authenticated_proxy(relay):
    """Use a real cleanup worker with deterministic fake relay transport."""
    proxy = WhepProxy(relay)
    active = {"alice", "bob"}

    def owner_active(owner):
        assert proxy._lock.acquire(timeout=0.5), "Auth must not run under the media lock."
        proxy._lock.release()
        return owner in active

    proxy.set_owner_validator(owner_active)
    calls = []
    deleted = threading.Event()

    def request(method, url, body=None):
        assert proxy._lock.acquire(timeout=0.5), "Relay I/O must not run under the media lock."
        proxy._lock.release()
        calls.append((method, url))
        if method == "POST":
            return 201, b"v=0\r\nanswer", {"Location": "/cam-1/whep/" + uuid4().hex}
        deleted.set()
        return 204, b"", {}

    proxy._request = request
    yield proxy, active, calls, deleted
    proxy.close()


def test_whep_authenticated_deletion_requires_the_same_session_owner(authenticated_proxy):
    proxy, _, calls, deleted = authenticated_proxy
    _, location = proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=time.time() + 60)
    identity = location.rsplit("/", 1)[1]
    for camera, owner in (("cam-2", "alice"), ("cam-1", "bob"), ("cam-1", None)):
        with pytest.raises(KeyError):
            proxy.delete(camera, identity, owner=owner)
    assert len(calls) == 1
    proxy.delete("cam-1", identity, owner="alice")
    assert deleted.wait(2)
    with pytest.raises(KeyError):
        proxy.delete("cam-1", identity, owner="alice")


def test_whep_expiry_revokes_without_another_browser_request(authenticated_proxy):
    proxy, _, _, deleted = authenticated_proxy
    proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=time.time() + 0.1)
    assert deleted.wait(2.5), "Periodic cleanup must revoke expired media independently of API traffic."


def test_whep_logout_revokes_only_its_owner_and_rejects_stale_bindings(authenticated_proxy):
    proxy, active, calls, deleted = authenticated_proxy
    expiry = time.time() + 60
    proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=expiry)
    proxy.create("cam-1", b"v=0\r\n", owner="bob", expires_at=expiry)
    active.remove("alice")
    proxy.revoke_owner("alice")
    assert deleted.wait(2)
    before = len(calls)
    with pytest.raises(ConnectionError, match="authorization expired"):
        proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=expiry)
    assert len(calls) == before
    assert any(session.owner == "bob" and not session.closing for session in proxy._sessions.values())


def test_whep_logout_during_relay_create_revokes_the_new_session(authenticated_proxy):
    proxy, active, _, deleted = authenticated_proxy
    entered, release = threading.Event(), threading.Event()
    original = proxy._request
    errors = []

    def request(method, url, body=None):
        if method == "POST":
            entered.set()
            assert release.wait(2)
        return original(method, url, body)

    def create():
        try:
            proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=time.time() + 60)
        except ConnectionError as error:
            errors.append(str(error))

    proxy._request = request
    worker = threading.Thread(target=create)
    worker.start()
    try:
        assert entered.wait(1)
        active.remove("alice")
        proxy.revoke_owner("alice")
    finally:
        release.set()
        worker.join(timeout=3)
    assert not worker.is_alive() and errors == ["Camera live video is unavailable."]
    assert deleted.wait(2)


def test_whep_failed_deletion_retries_and_retains_capacity(authenticated_proxy):
    proxy, active, _, _ = authenticated_proxy
    original = proxy._request
    attempts = []
    failed = threading.Event()

    def request(method, url, body=None):
        if method == "DELETE":
            attempts.append(url)
            if len(attempts) == 1:
                failed.set()
                return 503, b"", {}
        return original(method, url, body)

    proxy._request = request
    _, location = proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=time.time() + 60)
    identity = location.rsplit("/", 1)[1]
    active.remove("alice")
    proxy.revoke_owner("alice")
    assert failed.wait(1)
    proxy._deleting[identity].result(timeout=1)
    assert identity in proxy._sessions and proxy._sessions[identity].closing
    proxy._schedule_cleanup()
    proxy._deleting[identity].result(timeout=1)
    assert len(attempts) == 2 and identity not in proxy._sessions


def test_whep_cleanup_limits_parallel_relay_deletions(authenticated_proxy):
    proxy, active, _, _ = authenticated_proxy
    original = proxy._request
    entered, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    count = 0

    def request(method, url, body=None):
        nonlocal count
        if method == "DELETE":
            with lock:
                count += 1
                if count == 4:
                    entered.set()
                assert count <= 4 or release.is_set()
            assert release.wait(3)
        return original(method, url, body)

    proxy._request = request
    for _ in range(8):
        proxy.create("cam-1", b"v=0\r\n", owner="alice", expires_at=time.time() + 60)
    active.remove("alice")
    proxy.revoke_owner("alice")
    try:
        assert entered.wait(2)
        assert count == 4
    finally:
        release.set()
    proxy.close()
    assert count == 8 and not proxy._sessions
    with pytest.raises(ConnectionError):
        proxy.create("cam-1", b"v=0\r\n", owner="bob", expires_at=time.time() + 60)


def test_media_clients_disable_proxy_env_and_refuse_redirects(monkeypatch, relay, fence):
    """Use a real redirect response to verify auth cannot be forwarded elsewhere."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(302)
            self.send_header("Location", "/credential-destination")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        monkeypatch.setenv("NO_PROXY", "")
        config = MediaConfig(enabled=True, api_url=f"http://127.0.0.1:{server.server_port}", rtsp_url=relay.rtsp_url)
        source = MediaSource(
            config, "cam-1", "rtsp://camera/live", SimpleNamespace(check=lambda: None), transaction=fence.transaction
        )
        with pytest.raises(ConnectionError, match="Camera media relay is unavailable"):
            source.prepare()
        assert len(seen) == 1 and seen[0][0] == "/v3/config/paths/get/cam-1"
        assert seen[0][1] == authorization(TOKEN)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


@pytest.mark.parametrize("operation", ["prepare", "close"])
def test_expired_owner_cannot_modify_relay_before_local_loss_is_observed(attribute_database, relay, operation):
    """The database fence prevents stale PATCH/DELETE even before renewal notices takeover."""
    from boxmot_platform.attributes.streams import CameraJournal, CameraLease

    camera = "media-" + uuid4().hex[:12]
    calls = []
    try:
        with ExitStack() as resources:
            old = CameraLease(camera, "BOXMOT_ATTRIBUTES_DATABASE_URL", renew_s=60)
            resources.callback(old.close)
            journal = CameraJournal(old)
            resources.callback(journal.close)
            source = MediaSource(relay, camera, "rtsp://camera/live", old, transaction=journal.transaction)
            source._opener = SimpleNamespace(open=lambda request, **_kwargs: calls.append(request.method) or Response())
            source.prepare()
            assert calls == ["GET", "PATCH"]
            calls.clear()
            attribute_database.execute(
                "UPDATE boxmot_attributes.camera_leases SET expires_at=clock_timestamp()-interval '1 second' "
                "WHERE camera_id=%s",
                (camera,),
            )
            replacement = CameraLease(camera, "BOXMOT_ATTRIBUTES_DATABASE_URL", renew_s=60)
            resources.callback(replacement.close)
            assert replacement.epoch == old.epoch + 1 and not old.lost.is_set()
            if operation == "prepare":
                with pytest.raises(ConnectionError, match="Camera media relay is unavailable"):
                    source.prepare()
            else:
                source.close()
            assert calls == [] and old.lost.is_set()
            replacement.check()
    finally:
        attribute_database.execute("DELETE FROM boxmot_attributes.camera_leases WHERE camera_id=%s", (camera,))
