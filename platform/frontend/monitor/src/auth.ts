/** Browser session metadata only; OIDC tokens remain on the server. */
export type Session = {
  enabled: boolean;
  authenticated: boolean;
  user: { name: string; email?: string } | null;
  csrf_token: string | null;
};

type Listener = (session: Session, expired: boolean) => void;
let session: Session | null = null;
const listeners = new Set<Listener>();

export function subscribeSession(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function setSession(value: Session, expired = false): void {
  session = value;
  for (const listener of listeners) listener(value, expired);
}

export function anonymousSession(): Session {
  return { enabled: true, authenticated: false, user: null, csrf_token: null };
}

/** Fail closed when bootstrap is unavailable or malformed. */
export async function loadSession(signal: AbortSignal): Promise<Session> {
  const response = await fetch("/api/auth/session", {
    signal,
    cache: "no-store",
    credentials: "same-origin",
    redirect: "error",
  });
  if (!response.ok) throw new Error("Could not check your session.");
  const value = await response.json();
  if (
    !value ||
    typeof value.enabled !== "boolean" ||
    typeof value.authenticated !== "boolean" ||
    (value.enabled &&
      value.authenticated &&
      (!value.user ||
        typeof value.user.name !== "string" ||
        typeof value.csrf_token !== "string" ||
        !value.csrf_token))
  )
    throw new Error("Invalid session response.");
  return value as Session;
}

/** All gateway and WHEP requests share session expiry and CSRF handling. */
export async function apiFetch(
  path: string,
  options: RequestInit = {},
): Promise<Response> {
  const current = session;
  if (!current || (current.enabled && !current.authenticated))
    throw new Error("Sign in to continue.");
  const url = new URL(path, window.location.href);
  if (url.origin !== window.location.origin || url.username || url.password)
    throw new Error("Platform requests must use the dashboard origin.");
  const headers = new Headers(options.headers);
  const method = (options.method || "GET").toUpperCase();
  if (current.enabled && !["GET", "HEAD", "OPTIONS"].includes(method)) {
    if (!current.csrf_token) throw new Error("Missing session verification.");
    headers.set("X-CSRF-Token", current.csrf_token);
  }
  const response = await fetch(path, {
    ...options,
    headers,
    credentials: "same-origin",
    redirect: "error",
  });
  if (response.status === 401 && current.enabled && session === current)
    setSession(anonymousSession(), true);
  return response;
}
