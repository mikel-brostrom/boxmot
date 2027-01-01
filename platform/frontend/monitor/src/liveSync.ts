import type { Frame } from "./domain.ts";
import { releaseFrame } from "./live.ts";

export type LiveSyncStatus =
  | { kind: "independent" }
  | { kind: "waiting" }
  | { kind: "aligned"; skewS: number };

export type LiveSyncDelivery = { frame: Frame | null; status: LiveSyncStatus };
export type LiveSyncBinding = {
  coordinator: LiveFrameSynchronizer;
  groupId: string;
};
export type LiveDecodedSize = { width: number; height: number };
export type LiveSyncFrameOptions = {
  decodedSize?: LiveDecodedSize;
  remainingFreshnessMs?: number;
};

type Entry = {
  frame: Frame;
  receivedAt: number;
  expiresAt: number;
  bytes: number;
};
type Member = {
  cameraId: string;
  deliver: (delivery: LiveSyncDelivery) => void;
  queue: Entry[];
  scope: string | null;
  presentedAt: number;
  presentedId: string | null;
};
type Group = {
  members: Map<string, Member>;
  timer?: ReturnType<typeof setTimeout>;
  deadline?: number;
};
type Options = {
  maxSkewS?: number;
  maxWaitMs?: number;
  maxFramesPerCamera?: number;
  maxBytes?: number;
  now?: () => number;
  schedule?: typeof setTimeout;
  cancel?: typeof clearTimeout;
  release?: (frame: Frame | null) => void;
};

/**
 * Own queued images until a complete visible-camera batch can be presented.
 * Current live timestamps represent decoder receipt, not exposure time. Matching
 * them bounds preview skew without claiming source-clock synchronization.
 */
export class LiveFrameSynchronizer {
  private readonly groups = new Map<string, Group>();
  private readonly maxSkewS: number;
  private readonly maxWaitMs: number;
  private readonly maxFramesPerCamera: number;
  private readonly maxBytes: number;
  private readonly now: () => number;
  private readonly schedule: typeof setTimeout;
  private readonly cancel: typeof clearTimeout;
  private readonly release: (frame: Frame | null) => void;
  private queuedBytes = 0;

  constructor(options: Options = {}) {
    this.maxSkewS = options.maxSkewS ?? 0.1;
    this.maxWaitMs = options.maxWaitMs ?? 1500;
    this.maxFramesPerCamera = options.maxFramesPerCamera ?? 8;
    this.maxBytes = options.maxBytes ?? 24 * 1024 * 1024;
    this.now = options.now ?? (() => performance.now());
    this.schedule = options.schedule ?? globalThis.setTimeout.bind(globalThis);
    this.cancel = options.cancel ?? globalThis.clearTimeout.bind(globalThis);
    this.release = options.release ?? releaseFrame;
  }

  /** Register only a visible, enabled live view. A delivered frame changes owner. */
  register(
    groupId: string,
    cameraId: string,
    deliver: (delivery: LiveSyncDelivery) => void,
  ): {
    push: (frame: Frame, options?: LiveSyncFrameOptions) => void;
    clear: () => void;
    disconnect: () => void;
  } {
    let group = this.groups.get(groupId);
    if (!group) {
      group = { members: new Map() };
      this.groups.set(groupId, group);
    }
    const previous = group.members.get(cameraId);
    if (previous) this.empty(previous);
    const member: Member = {
      cameraId,
      deliver,
      queue: [],
      scope: null,
      presentedAt: -Infinity,
      presentedId: null,
    };
    group.members.set(cameraId, member);
    this.reset(group);
    const currentGroup = group;
    const connected = () =>
      this.groups.get(groupId) === currentGroup &&
      currentGroup.members.get(cameraId) === member;
    return {
      push: (frame, options) => {
        if (!connected()) {
          this.release(frame);
          return;
        }
        this.push(currentGroup, member, frame, options);
      },
      clear: () => {
        if (connected()) this.reset(currentGroup);
      },
      disconnect: () => {
        if (!connected()) return;
        this.empty(member);
        currentGroup.members.delete(cameraId);
        this.reset(currentGroup);
        if (!currentGroup.members.size) this.groups.delete(groupId);
      },
    };
  }

  /** Release every queued image and timer, including during React effect replay. */
  dispose(): void {
    for (const group of this.groups.values()) {
      this.cancelTimer(group);
      for (const member of group.members.values()) this.empty(member);
    }
    this.groups.clear();
  }

  private empty(member: Member): void {
    for (const entry of member.queue) {
      this.queuedBytes -= entry.bytes;
      this.release(entry.frame);
    }
    member.queue = [];
  }

  private cancelTimer(group: Group): void {
    if (group.timer !== undefined) this.cancel(group.timer);
    group.timer = undefined;
  }

  private reset(group: Group): void {
    this.cancelTimer(group);
    group.deadline = undefined;
    const status: LiveSyncStatus = {
      kind: group.members.size > 1 ? "waiting" : "independent",
    };
    for (const member of group.members.values()) {
      this.empty(member);
      member.presentedAt = -Infinity;
      member.presentedId = null;
      member.deliver({ frame: null, status });
    }
  }

  private expire(group: Group, now: number): void {
    // Never replace a matched pair with unrelated newest frames. A stalled
    // member clears the entire visible group instead of freezing old evidence.
    if (group.deadline !== undefined && group.deadline <= now) {
      group.deadline = undefined;
      for (const member of group.members.values()) {
        this.empty(member);
        member.deliver({ frame: null, status: { kind: "waiting" } });
      }
    } else {
      for (const member of group.members.values()) {
        member.queue = member.queue.filter((entry) => {
          if (entry.expiresAt > now) return true;
          this.queuedBytes -= entry.bytes;
          this.release(entry.frame);
          return false;
        });
      }
    }
  }

  private armExpiry(group: Group): void {
    this.cancelTimer(group);
    if (group.members.size < 2) return;
    const deadline = Math.min(
      group.deadline ?? Infinity,
      ...[...group.members.values()].flatMap((member) =>
        member.queue.map((entry) => entry.expiresAt),
      ),
    );
    if (!Number.isFinite(deadline)) return;
    group.timer = this.schedule(
      () => {
        group.timer = undefined;
        this.expire(group, this.now());
        this.armExpiry(group);
      },
      Math.max(0, deadline - this.now()),
    );
  }

  private push(
    group: Group,
    member: Member,
    frame: Frame,
    options: LiveSyncFrameOptions = {},
  ): void {
    const timestamp = frame.captured_at_unix_s;
    const scope = `${frame.session_id}:${frame.generation}`;
    if (frame.camera_id !== member.cameraId || !Number.isFinite(timestamp)) {
      this.release(frame);
      return;
    }
    if (member.scope !== null && member.scope !== scope) this.reset(group);
    member.scope = scope;
    if (
      timestamp <= member.presentedAt ||
      frame.id === member.presentedId ||
      member.queue.some((entry) => entry.frame.id === frame.id)
    ) {
      this.release(frame);
      return;
    }
    if (group.members.size === 1) {
      member.presentedAt = timestamp;
      member.presentedId = frame.id;
      member.deliver({ frame, status: { kind: "independent" } });
      return;
    }
    const now = this.now();
    this.expire(group, now);
    const { width, height } = options.decodedSize ?? frame;
    const bytes = frame.live_blob
      ? frame.live_blob.size + width * height * 4
      : 0;
    const freshness = options.remainingFreshnessMs ?? Infinity;
    if (
      !Number.isSafeInteger(width) ||
      !Number.isSafeInteger(height) ||
      width <= 0 ||
      height <= 0 ||
      !Number.isSafeInteger(bytes) ||
      bytes > this.maxBytes ||
      (options.remainingFreshnessMs !== undefined &&
        !Number.isFinite(freshness)) ||
      freshness <= 0
    ) {
      this.release(frame);
      return;
    }
    const entry: Entry = {
      frame,
      receivedAt: now,
      expiresAt: now + freshness,
      // Overlay coordinates use source dimensions. Charge actual decoded preview
      // pixels when supplied, since the JPEG can be much smaller than the source.
      bytes,
    };
    member.queue.push(entry);
    member.queue.sort(
      (left, right) =>
        left.frame.captured_at_unix_s - right.frame.captured_at_unix_s,
    );
    this.queuedBytes += entry.bytes;
    while (member.queue.length > this.maxFramesPerCamera) {
      const dropped = member.queue.shift()!;
      this.queuedBytes -= dropped.bytes;
      this.release(dropped.frame);
    }
    this.enforceBudget();
    group.deadline ??= now + this.maxWaitMs;
    this.armExpiry(group);
    this.match(group);
  }

  private enforceBudget(): void {
    while (this.queuedBytes > this.maxBytes) {
      let oldest: { member: Member; entry: Entry } | null = null;
      for (const group of this.groups.values()) {
        for (const member of group.members.values()) {
          for (const entry of member.queue) {
            if (!oldest || entry.receivedAt < oldest.entry.receivedAt)
              oldest = { member, entry };
          }
        }
      }
      if (!oldest) return;
      oldest.member.queue.splice(oldest.member.queue.indexOf(oldest.entry), 1);
      this.queuedBytes -= oldest.entry.bytes;
      this.release(oldest.entry.frame);
    }
  }

  private match(group: Group): void {
    const now = this.now();
    this.expire(group, now);
    const members = [...group.members.values()];
    if (members.some((member) => !member.queue.length)) return;
    const anchors = members
      .flatMap((member) =>
        member.queue.map((entry) => entry.frame.captured_at_unix_s),
      )
      .sort((left, right) => right - left);
    for (const anchor of anchors) {
      const batch = members.map((member) => {
        for (let index = member.queue.length - 1; index >= 0; index--) {
          const entry = member.queue[index];
          if (entry.frame.captured_at_unix_s <= anchor) return entry;
        }
        return null;
      });
      if (batch.some((entry) => entry === null)) continue;
      const selected = batch as Entry[];
      const earliest = Math.min(
        ...selected.map((entry) => entry.frame.captured_at_unix_s),
      );
      const skewS = anchor - earliest;
      if (skewS > this.maxSkewS + 1e-6) continue;
      this.cancelTimer(group);
      group.deadline = Math.min(
        now + this.maxWaitMs,
        ...selected.map((entry) => entry.expiresAt),
      );
      // Dequeue the complete batch before invoking any callback. React batches
      // the synchronous deliveries into one render; JPEGs are already decoded.
      members.forEach((member, index) => {
        const chosen = selected[index];
        const consumed = member.queue.splice(
          0,
          member.queue.indexOf(chosen) + 1,
        );
        for (const entry of consumed) {
          this.queuedBytes -= entry.bytes;
          if (entry !== chosen) this.release(entry.frame);
        }
        member.presentedAt = chosen.frame.captured_at_unix_s;
        member.presentedId = chosen.frame.id;
      });
      members.forEach((member, index) =>
        member.deliver({
          frame: selected[index].frame,
          status: { kind: "aligned", skewS },
        }),
      );
      this.armExpiry(group);
      return;
    }
  }
}
