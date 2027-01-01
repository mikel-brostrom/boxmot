import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import {
  anonymousSession,
  apiFetch,
  loadSession,
  setSession,
  subscribeSession,
} from "./auth.ts";

const originalFetch = globalThis.fetch;
const originalWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
Object.defineProperty(globalThis, "window", {
  configurable: true,
  value: {
    location: { href: "https://boxmot.test/", origin: "https://boxmot.test" },
  },
});
afterEach(() => {
  globalThis.fetch = originalFetch;
});
process.on("exit", () => {
  if (originalWindow)
    Object.defineProperty(globalThis, "window", originalWindow);
  else Reflect.deleteProperty(globalThis, "window");
});
const signedIn = () => ({
  enabled: true,
  authenticated: true,
  user: { name: "Alex" },
  csrf_token: "session-csrf",
});

test("same-origin mutations include CSRF for JSON and WHEP methods", async () => {
  setSession(signedIn());
  const requests: RequestInit[] = [];
  globalThis.fetch = async (_input, options) => {
    requests.push(options!);
    return new Response(null, { status: 204 });
  };
  for (const method of ["POST", "PATCH", "PUT", "DELETE"])
    await apiFetch("/media/camera/whep", {
      method,
      headers: { "Content-Type": "application/sdp" },
    });
  for (const request of requests) {
    const headers = new Headers(request.headers);
    assert.equal(headers.get("X-CSRF-Token"), "session-csrf");
    assert.equal(headers.get("Content-Type"), "application/sdp");
    assert.equal(request.credentials, "same-origin");
    assert.equal(request.redirect, "error");
  }
  await apiFetch("/api/cameras");
  assert.equal(
    new Headers(requests.at(-1)?.headers).has("X-CSRF-Token"),
    false,
  );
});

test("anonymous and off-origin requests never reach the network", async () => {
  let requests = 0;
  globalThis.fetch = async () => {
    requests++;
    return new Response();
  };
  setSession(anonymousSession());
  await assert.rejects(apiFetch("/api/cameras"), /Sign in/);
  setSession(signedIn());
  await assert.rejects(
    apiFetch("https://other.test/", { method: "POST" }),
    /dashboard origin/,
  );
  await assert.rejects(
    apiFetch("https://name:password@boxmot.test/"),
    /dashboard origin/,
  );
  assert.equal(requests, 0);
});

test("open mode needs no CSRF and does not turn unrelated 401 into sign-in", async () => {
  const changes: boolean[] = [];
  setSession({
    enabled: false,
    authenticated: false,
    user: null,
    csrf_token: null,
  });
  const unsubscribe = subscribeSession((_session, expired) =>
    changes.push(expired),
  );
  globalThis.fetch = async (_input, options) => {
    assert.equal(new Headers(options?.headers).has("X-CSRF-Token"), false);
    return new Response(null, { status: 401 });
  };
  await apiFetch("/api/registry/cameras", { method: "POST" });
  assert.deepEqual(changes, []);
  unsubscribe();
});

test("session expiry notifies once and blocks subsequent polling", async () => {
  setSession(signedIn());
  let requests = 0;
  const changes: boolean[] = [];
  const unsubscribe = subscribeSession((_session, expired) =>
    changes.push(expired),
  );
  globalThis.fetch = async () => {
    requests++;
    return new Response(null, { status: 401 });
  };
  const responses = await Promise.all([
    apiFetch("/api/cameras"),
    apiFetch("/api/camera-groups"),
  ]);
  assert.deepEqual(
    responses.map((response) => response.status),
    [401, 401],
  );
  assert.deepEqual(changes, [true]);
  await assert.rejects(apiFetch("/api/cameras"), /Sign in/);
  assert.equal(requests, 2);
  unsubscribe();
});

test("bootstrap rejects unavailable or malformed session data", async () => {
  for (const body of [
    {},
    { enabled: true, authenticated: true },
    { enabled: "false" },
  ]) {
    globalThis.fetch = async () => Response.json(body);
    await assert.rejects(
      loadSession(new AbortController().signal),
      /Invalid session/,
    );
  }
  globalThis.fetch = async () => new Response(null, { status: 503 });
  await assert.rejects(
    loadSession(new AbortController().signal),
    /Could not check/,
  );
  const session = signedIn();
  globalThis.fetch = async () => Response.json(session);
  assert.deepEqual(await loadSession(new AbortController().signal), session);
});
