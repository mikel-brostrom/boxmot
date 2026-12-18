export type RecordingLimits = {
  enabled: boolean;
  materializations_enabled?: boolean;
  max_frames: number;
  max_file_bytes: number;
  max_upload_bytes: number;
  max_total_bytes?: number;
  max_recordings?: number;
};

export type FolderSelection = {
  name: string;
  directory: string;
  files: { path: string; file: File }[];
  frameCount: number;
  totalBytes: number;
  fps: number | null;
};

/** Use a readable, valid registry ID without silently replacing an existing source. */
export function recordingCameraId(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 20)
      .replace(/-+$/g, "") || "recording"
  );
}

/** Allocate a readable camera ID without colliding with existing or selected cameras. */
export function uniqueRecordingCameraId(
  name: string,
  usedIds: Iterable<string>,
): string {
  const used = new Set(usedIds);
  const base = recordingCameraId(name);
  let candidate = base;
  for (let number = 2; used.has(candidate); number += 1) {
    const suffix = `-${number}`;
    candidate = `${base.slice(0, 20 - suffix.length).replace(/-+$/g, "")}${suffix}`;
  }
  return candidate;
}

/** Discover image sequences and their own MOT metadata, excluding annotations. */
export async function inspectFolder(
  input: File[],
  limits: RecordingLimits,
): Promise<FolderSelection[]> {
  const entries = input.map((file) => ({
    file,
    path: file.webkitRelativePath || file.name,
  }));
  const parent = (path: string) => path.split("/").slice(0, -1).join("/");
  const frameGroups = new Map<string, typeof entries>();
  const metadataGroups = new Map<string, typeof entries>();
  for (const entry of entries) {
    const group = /\.(jpe?g|png)$/i.test(entry.path)
      ? frameGroups
      : /(^|\/)seqinfo\.ini$/i.test(entry.path)
        ? metadataGroups
        : null;
    if (!group) continue;
    const directory = parent(entry.path);
    const grouped = group.get(directory) || [];
    grouped.push(entry);
    group.set(directory, grouped);
  }
  if (!frameGroups.size)
    throw new Error("Choose a folder containing JPEG or PNG frames.");

  const folders: FolderSelection[] = [];
  const directories = [...frameGroups.keys()].sort((a, b) =>
    a.localeCompare(b, "en", { numeric: true }),
  );
  for (const directory of directories) {
    const frames = frameGroups.get(directory)!;
    const invalid = (message: string) =>
      new Error(`${directory || "Recording"}: ${message}`);
    if (frames.length > limits.max_frames)
      throw invalid(
        `This sequence has too many frames. The limit is ${limits.max_frames.toLocaleString()}.`,
      );
    const metadataParent = directory.endsWith("/img1")
      ? parent(directory)
      : directory === "img1"
        ? ""
        : directory;
    const metadata = [...new Set([directory, metadataParent])].flatMap(
      (path) => metadataGroups.get(path) || [],
    );
    if (metadata.length > 1)
      throw invalid("The sequence contains more than one seqinfo.ini file.");
    const files = [
      ...frames.sort((a, b) =>
        a.path.localeCompare(b.path, "en", { numeric: true }),
      ),
      ...metadata,
    ];
    if (files.some(({ file }) => file.size > limits.max_file_bytes))
      throw invalid(
        `Each file must be smaller than ${Math.round(limits.max_file_bytes / 1024 / 1024)} MB.`,
      );
    if (metadata.some(({ file }) => file.size > 64 * 1024))
      throw invalid("seqinfo.ini must be at most 64 KB.");
    const totalBytes = files.reduce((total, { file }) => total + file.size, 0);
    if (totalBytes > limits.max_upload_bytes)
      throw invalid(
        `The sequence exceeds the ${Math.round(limits.max_upload_bytes / 1024 / 1024)} MB upload limit.`,
      );
    let fps: number | null = null;
    if (metadata.length) {
      const text = await metadata[0].file.text();
      let inSequence = false;
      for (const line of text.split(/\r?\n/)) {
        const section = line.trim().match(/^\[([^\]]+)\]$/);
        if (section) inSequence = section[1].toLowerCase() === "sequence";
        const rate = inSequence && line.match(/^\s*frameRate\s*=\s*(.*?)\s*$/i);
        if (rate) fps = Number(rate[1]);
      }
      if (fps === null || !Number.isFinite(fps) || fps <= 0 || fps > 240)
        throw invalid(
          "seqinfo.ini must contain a valid [Sequence] frameRate between 0 and 240.",
        );
    }
    const parts = directory.split("/").filter(Boolean);
    const name =
      (parts.at(-1)?.toLowerCase() === "img1" ? parts.at(-2) : parts.at(-1)) ||
      "Recording";
    folders.push({
      name,
      directory,
      files,
      frameCount: frames.length,
      totalBytes,
      fps,
    });
  }
  return folders;
}
