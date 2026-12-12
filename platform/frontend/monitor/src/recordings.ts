export type RecordingLimits = {
  enabled: boolean;
  max_frames: number;
  max_file_bytes: number;
  max_upload_bytes: number;
};

export type FolderSelection = {
  name: string;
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

/** Select one image sequence and its optional MOT metadata, excluding annotations. */
export async function inspectFolder(
  input: File[],
  limits: RecordingLimits,
): Promise<FolderSelection> {
  const entries = input.map((file) => ({
    file,
    path: file.webkitRelativePath || file.name,
  }));
  const frames = entries.filter(({ path }) => /\.(jpe?g|png)$/i.test(path));
  if (!frames.length)
    throw new Error("Choose a folder containing JPEG or PNG frames.");
  const parent = (path: string) => path.split("/").slice(0, -1).join("/");
  const directory = parent(frames[0].path);
  if (frames.some(({ path }) => parent(path) !== directory))
    throw new Error(
      "Choose one sequence at a time, or its img1 folder. This folder contains multiple image folders.",
    );
  if (frames.length > limits.max_frames)
    throw new Error(
      `This sequence has too many frames. The limit is ${limits.max_frames.toLocaleString()}.`,
    );
  const metadataParent = directory.endsWith("/img1")
    ? parent(directory)
    : directory === "img1"
      ? ""
      : directory;
  const metadata = entries.filter(
    ({ path }) =>
      /(^|\/)seqinfo\.ini$/i.test(path) &&
      [directory, metadataParent].includes(parent(path)),
  );
  if (metadata.length > 1)
    throw new Error("The sequence contains more than one seqinfo.ini file.");
  const files = [
    ...frames.sort((a, b) =>
      a.path.localeCompare(b.path, "en", { numeric: true }),
    ),
    ...metadata,
  ];
  if (files.some(({ file }) => file.size > limits.max_file_bytes))
    throw new Error(
      `Each file must be smaller than ${Math.round(limits.max_file_bytes / 1024 / 1024)} MB.`,
    );
  const totalBytes = files.reduce((total, { file }) => total + file.size, 0);
  if (totalBytes > limits.max_upload_bytes)
    throw new Error(
      `The folder exceeds the ${Math.round(limits.max_upload_bytes / 1024 / 1024)} MB upload limit.`,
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
      throw new Error(
        "seqinfo.ini must contain a valid [Sequence] frameRate between 0 and 240.",
      );
  }
  const parts = directory.split("/").filter(Boolean);
  const name =
    (parts.at(-1)?.toLowerCase() === "img1" ? parts.at(-2) : parts.at(-1)) ||
    "Recording";
  return { name, files, frameCount: frames.length, totalBytes, fps };
}
