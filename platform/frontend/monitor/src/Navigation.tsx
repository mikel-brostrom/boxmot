import { useEffect, useRef, useState } from "react";
import { Brand } from "./Brand";

export const pages = {
  monitor: {
    path: "live",
    label: "Live view",
    description:
      "Watch your cameras. Select an object to see its details and history.",
  },
  recordings: {
    path: "recordings",
    label: "Recordings",
    description: "Play uploaded recordings with their saved tracking results.",
  },
  incidents: {
    path: "incidents",
    label: "Alerts",
    description:
      "Review triggered alerts, check the evidence and mark them as reviewed.",
  },
  investigate: {
    path: "search",
    label: "Search",
    description: "Find recorded objects by camera, time or appearance.",
  },
  cameras: {
    path: "cameras",
    label: "Cameras",
    description: "Connect camera feeds and organize them into groups.",
  },
  analytics: {
    path: "analysis",
    label: "Rules",
    description:
      "Set up counting and alerts for each camera, or reuse an existing rule.",
  },
  calibration: {
    path: "calibration",
    label: "Calibration",
    description:
      "Align overlapping cameras to link objects across their views.",
  },
  research: {
    path: "research",
    label: "Research",
    description:
      "Prepare datasets, reuse materializations and compare tracker experiments.",
  },
} as const;

export type WorkspaceName = keyof typeof pages;

export function workspaceFromHash(hash: string): WorkspaceName {
  return (
    (Object.keys(pages) as WorkspaceName[]).find(
      (key) => `#${pages[key].path}` === hash,
    ) || "monitor"
  );
}

/** Keep frequent tasks separate from configuration and specialist tools. */
export function Navigation({
  workspace,
  navigate,
  alertCount,
  alertCountUnavailable,
  researchEnabled = false,
}: {
  workspace: WorkspaceName;
  navigate: (workspace: WorkspaceName) => void;
  alertCount: number | null;
  alertCountUnavailable: boolean;
  researchEnabled?: boolean;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(workspace === "calibration");
  const toggle = useRef<HTMLButtonElement>(null);
  const alertCountDescription = alertCountUnavailable
    ? "The number of alerts needing review is unavailable. Retrying."
    : alertCount === null
      ? ""
      : `${alertCount} alerts need review across all cameras.`;
  useEffect(() => {
    if (workspace === "calibration") setAdvancedOpen(true);
  }, [workspace]);
  function item(name: WorkspaceName) {
    return (
      <a
        key={name}
        href={`#${pages[name].path}`}
        aria-current={workspace === name ? "page" : undefined}
        aria-describedby={
          name === "incidents" ? "alert-count-description" : undefined
        }
        title={name === "incidents" ? alertCountDescription : undefined}
        onClick={(event) => {
          if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)
            return;
          event.preventDefault();
          setMenuOpen(false);
          navigate(name);
        }}
      >
        {pages[name].label}
        {name === "incidents" &&
          (alertCountUnavailable || Boolean(alertCount)) && (
            <span className="nav-alert-count" aria-hidden="true">
              {alertCountUnavailable
                ? "?"
                : alertCount! > 99
                  ? "99+"
                  : alertCount}
            </span>
          )}
      </a>
    );
  }
  return (
    <>
      <a
        className="skip-link"
        href="#page-title"
        onClick={(event) => {
          event.preventDefault();
          document.getElementById("page-title")?.focus();
        }}
      >
        Skip to content
      </a>
      <div className="mobile-navigation">
        <a
          href="#live"
          className="brand"
          aria-label="BoxMOT home"
          onClick={(event) => {
            event.preventDefault();
            setMenuOpen(false);
            navigate("monitor");
          }}
        >
          <Brand />
        </a>
        <button
          ref={toggle}
          aria-expanded={menuOpen}
          aria-controls="main-navigation"
          onClick={() => setMenuOpen((opened) => !opened)}
        >
          {menuOpen ? "Close menu" : "Menu"}
        </button>
      </div>
      <aside
        className={`rail ${menuOpen ? "is-open" : ""}`}
        onKeyDown={(event) => {
          if (event.key === "Escape" && menuOpen) {
            setMenuOpen(false);
            toggle.current?.focus();
          }
        }}
      >
        <a
          href="#live"
          className="brand"
          aria-label="BoxMOT home"
          onClick={(event) => {
            event.preventDefault();
            setMenuOpen(false);
            navigate("monitor");
          }}
        >
          <Brand />
        </a>
        <nav id="main-navigation" aria-label="Main navigation">
          <div
            className="nav-group"
            role="group"
            aria-labelledby="workspace-heading"
          >
            <p id="workspace-heading">Workspace</p>
            {item("monitor")}
            {item("recordings")}
            {item("incidents")}
            <span id="alert-count-description" className="visually-hidden">
              {alertCountDescription}
            </span>
            {item("investigate")}
          </div>
          <div
            className="nav-group"
            role="group"
            aria-labelledby="setup-heading"
          >
            <p id="setup-heading">Setup</p>
            {item("cameras")}
            {item("analytics")}
          </div>
          <details
            className="nav-advanced"
            open={advancedOpen}
            onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}
          >
            <summary>Advanced</summary>
            {item("calibration")}
          </details>
          {researchEnabled && (
            <div className="nav-group" role="group" aria-label="Research tools">
              {item("research")}
            </div>
          )}
        </nav>
      </aside>
    </>
  );
}
