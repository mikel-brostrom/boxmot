"""Small namespace-scoped Kubernetes client for registry-owned camera resources."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import ssl
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

_RESOURCES = {
    "ConfigMap": ("api/v1", "configmaps"),
    "Service": ("api/v1", "services"),
    "PersistentVolumeClaim": ("api/v1", "persistentvolumeclaims"),
    "Deployment": ("apis/apps/v1", "deployments"),
    "CronJob": ("apis/batch/v1", "cronjobs"),
    "Pod": ("api/v1", "pods"),
}
_NAME = re.compile(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?\Z")
_OWNER = "boxmot-camera-registry"
_HASH = "boxmot.io/desired-hash"
_UNREAD = object()


class KubernetesError(RuntimeError):
    """A sanitized Kubernetes failure safe to expose in registry status."""


class OwnershipConflict(KubernetesError):
    """A resource exists but belongs to another configuration owner."""


class _NoRedirect(HTTPRedirectHandler):
    """Never forward a service-account token to a redirected endpoint."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class KubernetesClient:
    """Use projected in-cluster credentials without reading camera Secrets.

    This client cannot send arbitrary requests or delete resources. It only
    supports the workload kinds installed by the administrator's Helm profile.
    Tokens are reread for every request so projected token rotation works.
    """

    def __init__(self, namespace: str, *, service_account_dir: Path | None = None) -> None:
        if not _NAME.fullmatch(namespace):
            raise ValueError("Controller namespace must be a DNS label.")
        self.namespace = namespace
        directory = service_account_dir or Path("/var/run/secrets/kubernetes.io/serviceaccount")
        self.token_path = directory / "token"
        host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        port = os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        self.origin = f"https://{host}:{int(port)}"
        context = ssl.create_default_context(cafile=str(directory / "ca.crt"))
        self.opener = build_opener(HTTPSHandler(context=context), ProxyHandler({}), _NoRedirect())

    def _request(
        self, method: str, kind: str, name: str | None = None, body: dict[str, Any] | None = None,
        *, query: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Make one bounded API request and suppress server bodies/credentials."""
        if kind not in _RESOURCES or (name is not None and not _NAME.fullmatch(name)):
            raise ValueError("Unsupported Kubernetes resource identity.")
        base, resource = _RESOURCES[kind]
        path = f"/{base}/namespaces/{self.namespace}/{resource}"
        if name is not None:
            path += f"/{name}"
        if query:
            path += "?" + urlencode(query)
        request = Request(
            self.origin + path,
            data=None if body is None else json.dumps(body, allow_nan=False).encode(),
            method=method,
            headers={
                "Authorization": f"Bearer {self.token_path.read_text().strip()}",
                "Content-Type": "application/json",
            },
        )
        try:
            with self.opener.open(request, timeout=10) as response:
                payload = response.read(2 * 1024 * 1024 + 1)
                if len(payload) > 2 * 1024 * 1024:
                    raise KubernetesError("Kubernetes response exceeds the controller limit.")
                result = json.loads(payload)
                if not isinstance(result, dict):
                    raise KubernetesError("Kubernetes returned an invalid object.")
                return result
        except HTTPError as exc:
            if exc.code == 404 and method == "GET":
                return None
            raise KubernetesError(f"Kubernetes {kind} request failed (HTTP {exc.code}).") from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise KubernetesError("Kubernetes API connection failed.") from None

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        """Fetch one known resource by name."""
        return self._request("GET", kind, name)

    def camera_pods(self) -> list[dict[str, Any]]:
        """List bounded camera pods, including terminating pods from older generations.

        Camera labels also cover workloads created before registry pod labels
        were introduced. The scheduler verifies Deployment ownership separately.
        """
        query = {"labelSelector": "boxmot.io/camera", "limit": "64"}
        pods = []
        for _ in range(16):
            response = self._request("GET", "Pod", query=query)
            if not isinstance(response, dict) or not isinstance(response.get("items"), list):
                raise KubernetesError("Kubernetes returned an invalid camera pod list.")
            if any(not isinstance(item, dict) for item in response["items"]):
                raise KubernetesError("Kubernetes returned an invalid camera pod list.")
            pods.extend(response["items"])
            if len(pods) > 1024:
                break
            token = response.get("metadata", {}).get("continue", "")
            if not token:
                return pods
            if not isinstance(token, str) or len(token) > 4096:
                break
            query["continue"] = token
        raise KubernetesError("Camera pod list exceeds the controller limit.")

    def create(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Create a resource in this namespace."""
        if manifest["kind"] == "Pod":
            raise ValueError("The controller may only observe pods.")
        return self._request("POST", manifest["kind"], body=manifest) or {}

    def replace(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Replace an owned resource using its resourceVersion concurrency fence."""
        if manifest["kind"] == "Pod":
            raise ValueError("The controller may only observe pods.")
        return self._request("PUT", manifest["kind"], manifest["metadata"]["name"], manifest) or {}


def assert_owned(resource: dict[str, Any], scope: str, camera_id: str) -> None:
    """Refuse to adopt Helm workloads or another registry's objects."""
    labels = resource.get("metadata", {}).get("labels", {})
    if (
        labels.get("app.kubernetes.io/managed-by") != _OWNER
        or labels.get("boxmot.io/registry-scope") != scope
        or labels.get("boxmot.io/camera") != camera_id
    ):
        raise OwnershipConflict("Resource already exists under a different owner; it was not changed.")


def desired_resource(manifest: dict[str, Any], namespace: str, scope: str, camera_id: str) -> dict[str, Any]:
    """Stamp ownership and a stable desired-spec digest on an administrator template."""
    result = copy.deepcopy(manifest)
    metadata = result.setdefault("metadata", {})
    metadata["namespace"] = namespace
    labels = metadata.setdefault("labels", {})
    labels.update(
        {"app.kubernetes.io/managed-by": _OWNER, "boxmot.io/registry-scope": scope, "boxmot.io/camera": camera_id}
    )
    annotations = metadata.setdefault("annotations", {})
    annotations.pop(_HASH, None)
    annotations[_HASH] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result


def apply_resource(
    client: Any,
    desired: dict[str, Any],
    *,
    scope: str,
    camera_id: str,
    existing: Any = _UNREAD,
) -> dict[str, Any]:
    """Idempotently reconcile owned resources; preserve allocated Service/PVC state."""
    kind, name = desired["kind"], desired["metadata"]["name"]
    if existing is _UNREAD:
        existing = client.get(kind, name)
    if existing is None:
        return client.create(desired)
    assert_owned(existing, scope, camera_id)
    # Volume data is retained. Storage configuration is immutable for this first
    # version, and is never resized or replaced as a side effect of profile edits.
    if kind == "PersistentVolumeClaim":
        return existing
    if _matches_desired(existing, desired):
        return existing
    result = copy.deepcopy(desired)
    result["metadata"]["resourceVersion"] = existing["metadata"]["resourceVersion"]
    if kind == "Service":
        for field in ("clusterIP", "clusterIPs", "ipFamilies", "ipFamilyPolicy", "healthCheckNodePort"):
            if field in existing.get("spec", {}):
                result["spec"][field] = existing["spec"][field]
    if kind == "Deployment" and existing.get("spec", {}).get("selector") != result["spec"]["selector"]:
        raise OwnershipConflict("Deployment selector differs from its registered identity; it was not changed.")
    return client.replace(result)


def _quantity(value: Any) -> Decimal | None:
    """Compare API-canonicalized resource quantities without floating-point loss."""
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))([eE][+-]?\d+|[numkKMGTPE]|[KMGTPE]i)?", str(value))
    if match is None:
        return None
    number, suffix = match.groups()
    suffix = suffix or ""
    decimal_powers = {"": 0, "n": -9, "u": -6, "m": -3, "k": 3, "K": 3, "M": 6, "G": 9, "T": 12, "P": 15, "E": 18}
    try:
        if suffix.endswith("i"):
            factor = Decimal(1024) ** ("KMGTPE".index(suffix[0]) + 1)
        elif suffix in decimal_powers:
            factor = Decimal(10) ** decimal_powers[suffix]
        else:
            factor = Decimal(10) ** int(suffix[1:])
        return Decimal(number) * factor
    except (DecimalException, OverflowError):
        return None


def _matches_desired(existing: Any, desired: Any, path: tuple[str, ...] = ()) -> bool:
    """Compare authored fields while allowing Kubernetes defaulted fields."""
    if isinstance(desired, dict):
        return isinstance(existing, dict) and all(
            key in existing and _matches_desired(existing[key], value, (*path, key)) for key, value in desired.items()
        )
    if isinstance(desired, list):
        return (
            isinstance(existing, list)
            and len(existing) == len(desired)
            and all(_matches_desired(left, right, path) for left, right in zip(existing, desired))
        )
    if len(path) >= 3 and path[-3] == "resources" and path[-2] in {"requests", "limits"}:
        quantity = _quantity(desired)
        if quantity is not None:
            return _quantity(existing) == quantity
    return existing == desired
