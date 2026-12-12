import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { Brand } from "./Brand";
import {
  anonymousSession,
  apiFetch,
  loadSession,
  setSession,
  subscribeSession,
  type Session,
} from "./auth";

const SessionContext = createContext<Session | null>(null);

/** Load session before mounting components that fetch camera data. */
export function Authentication({ children }: { children: ReactNode }) {
  const [session, updateSession] = useState<Session | null>(null);
  const [error, setError] = useState(false);
  const [expired, setExpired] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [loginFailed] = useState(
    () =>
      new URLSearchParams(window.location.search).get("auth_error") ===
      "login_failed",
  );
  useEffect(() => {
    const controller = new AbortController();
    const unsubscribe = subscribeSession((value, ended) => {
      updateSession(value);
      setExpired(ended);
    });
    setError(false);
    loadSession(controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setSession(value);
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => {
      controller.abort();
      unsubscribe();
    };
  }, [attempt]);
  if (session && (!session.enabled || session.authenticated))
    return (
      <SessionContext.Provider value={session}>
        {children}
      </SessionContext.Provider>
    );
  return (
    <main className="auth-page">
      <section className="auth-card" aria-label="BoxMOT sign in">
        <span className="auth-brand">
          <Brand />
        </span>
        <span className="eyebrow">CAMERA OPERATIONS</span>
        <h1>
          {error
            ? "Connection unavailable"
            : session
              ? "Your observation workspace."
              : "Connecting to your workspace…"}
        </h1>
        {error ? (
          <>
            <p role="alert">
              We couldn’t check your session. Try again to continue.
            </p>
            <button
              className="button primary"
              onClick={() => setAttempt((value) => value + 1)}
            >
              Retry connection
            </button>
          </>
        ) : session ? (
          <>
            <p>
              Sign in to view cameras, review incidents and manage your
              workspace.
            </p>
            {(expired || loginFailed) && (
              <p className="auth-message" role="alert">
                {expired
                  ? "Your session has ended. Sign in again to continue."
                  : "Sign-in could not be completed. Please try again."}
              </p>
            )}
            <a className="button primary auth-signin" href="/auth/login">
              Sign in
            </a>
          </>
        ) : (
          <p role="status">Checking your session…</p>
        )}
      </section>
    </main>
  );
}

export function SessionControls() {
  const session = useContext(SessionContext);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  if (!session?.enabled || !session.authenticated) return null;
  async function logout() {
    setBusy(true);
    setError(false);
    try {
      const response = await apiFetch("/auth/logout", { method: "POST" });
      if (!response.ok && response.status !== 401)
        throw new Error("Sign-out failed.");
      setSession(anonymousSession());
    } catch {
      setError(true);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="session-controls">
      <span title={session.user?.email}>Signed in as {session.user?.name}</span>
      <button
        className="text-button"
        disabled={busy}
        onClick={() => void logout()}
      >
        {busy ? "Signing out…" : "Sign out"}
      </button>
      {error && <span role="alert">Could not sign out. Try again.</span>}
    </div>
  );
}
