import { strict as assert } from "node:assert";
import { test } from "node:test";
import {
  inspectFolder,
  recordingCameraId,
  uniqueRecordingCameraId,
} from "./recordings.ts";

const limits = {
  enabled: true,
  max_frames: 10,
  max_file_bytes: 4096,
  max_upload_bytes: 8192,
};
function file(path: string, content = "frame"): File {
  return Object.defineProperty(
    new File([content], path.split("/").at(-1)!),
    "webkitRelativePath",
    { value: path },
  );
}

test("MOT sequence keeps natural frame order, original frame rate and excludes annotations", async () => {
  const [folder] = await inspectFolder(
    [
      file("MOT17-05/img1/10.jpg"),
      file("MOT17-05/img1/2.jpg"),
      file("MOT17-05/img1/1.png"),
      file(
        "MOT17-05/seqinfo.ini",
        "[Sequence]\nname=MOT17-05\nframeRate=14\nseqLength=3\n",
      ),
      file("MOT17-05/gt/gt.txt"),
      file("MOT17-05/det/det.txt"),
    ],
    limits,
  );
  assert.equal(folder.name, "MOT17-05");
  assert.equal(folder.directory, "MOT17-05/img1");
  assert.equal(folder.fps, 14);
  assert.equal(folder.frameCount, 3);
  assert.deepEqual(
    folder.files.map(({ path }) => path),
    [
      "MOT17-05/img1/1.png",
      "MOT17-05/img1/2.jpg",
      "MOT17-05/img1/10.jpg",
      "MOT17-05/seqinfo.ini",
    ],
  );
  assert.equal(
    folder.totalBytes,
    folder.files.reduce((sum, { file }) => sum + file.size, 0),
  );
});

test("plain image folders allow an explicit frame rate and valid stable camera IDs", async () => {
  const [folder] = await inspectFolder(
    [file("North Entrance/001.JPG")],
    limits,
  );
  assert.equal(folder.name, "North Entrance");
  assert.equal(folder.fps, null);
  assert.equal(recordingCameraId(folder.name), "north-entrance");
  assert.equal(recordingCameraId("---"), "recording");
  assert.match(
    recordingCameraId("A very long recording name!"),
    /^[a-z0-9][a-z0-9-]{0,18}[a-z0-9]$/,
  );
});

test("full MOT root discovers train/test sequences with local metadata and preserves detector variants", async () => {
  const folders = await inspectFolder(
    [
      file("MOT17/train/MOT17-10-SDP/img1/1.jpg"),
      file("MOT17/train/MOT17-10-SDP/seqinfo.ini", "[Sequence]\nframeRate=14"),
      file("MOT17/train/MOT17-2-FRCNN/img1/10.jpg"),
      file("MOT17/train/MOT17-2-FRCNN/img1/2.jpg"),
      file("MOT17/train/MOT17-2-FRCNN/seqinfo.ini", "[Sequence]\nframeRate=30"),
      file("MOT17/train/MOT17-2-DPM/img1/1.jpg"),
      file("MOT17/train/MOT17-2-DPM/seqinfo.ini", "[Sequence]\nframeRate=30"),
      file("MOT17/train/MOT17-2-SDP/img1/1.jpg"),
      file("MOT17/train/MOT17-2-SDP/seqinfo.ini", "[Sequence]\nframeRate=30"),
      file("MOT17/test/MOT17-3-SDP/img1/1.jpg"),
      file("MOT17/test/MOT17-3-SDP/seqinfo.ini", "[SEQUENCE]\nframeRate=25"),
      file("MOT17/train/MOT17-2-DPM/gt/gt.txt"),
      file("MOT17/train/MOT17-2-DPM/det/det.txt"),
      file("MOT17/README.md"),
      file("MOT17/unrelated/seqinfo.ini", "invalid unused metadata"),
    ],
    limits,
  );
  assert.deepEqual(
    folders.map(({ name, fps }) => ({ name, fps })),
    [
      { name: "MOT17-3-SDP", fps: 25 },
      { name: "MOT17-2-DPM", fps: 30 },
      { name: "MOT17-2-FRCNN", fps: 30 },
      { name: "MOT17-2-SDP", fps: 30 },
      { name: "MOT17-10-SDP", fps: 14 },
    ],
  );
  assert.deepEqual(
    folders[2].files.map(({ path }) => path),
    [
      "MOT17/train/MOT17-2-FRCNN/img1/2.jpg",
      "MOT17/train/MOT17-2-FRCNN/img1/10.jpg",
      "MOT17/train/MOT17-2-FRCNN/seqinfo.ini",
    ],
  );
  assert.equal(
    folders.reduce((sum, folder) => sum + folder.frameCount, 0),
    6,
  );
  assert.equal(
    folders.every(({ files }) =>
      files.every(({ path }) => !/gt|det|README/.test(path)),
    ),
    true,
  );
});

test("independent image folders and img1-only selections retain explicit FPS and distinct paths", async () => {
  const folders = await inspectFolder(
    [file("dataset/train/Entrance/1.jpg"), file("dataset/test/Entrance/1.png")],
    limits,
  );
  assert.deepEqual(
    folders.map(({ name }) => name),
    ["Entrance", "Entrance"],
  );
  assert.deepEqual(
    folders.map(({ directory }) => directory),
    ["dataset/test/Entrance", "dataset/train/Entrance"],
  );
  assert.equal(
    folders.every(({ fps }) => fps === null),
    true,
  );
  const [img1] = await inspectFolder([file("img1/001.jpg")], limits);
  assert.equal(img1.name, "Recording");
  assert.equal(img1.fps, null);
  const [bare] = await inspectFolder([file("001.jpg")], limits);
  assert.equal(bare.directory, "");
  assert.equal(bare.name, "Recording");
});

test("camera IDs remain unique for repeated names, truncation collisions and existing cameras", () => {
  const used = new Set(["north-entrance", "north-entrance-2"]);
  assert.equal(
    uniqueRecordingCameraId("North Entrance", used),
    "north-entrance-3",
  );
  assert.equal(used.size, 2);
  const names = [
    "MOT17-very-long-sequence-name-FRCNN",
    "MOT17-very-long-sequence-name-SDP",
    "MOT17-very-long-sequence-name-DPM",
    ...Array.from({ length: 10 }, () => "MOT17-very-long-sequence-name-FRCNN"),
    "---",
    "???",
    "A",
    "A",
  ];
  for (const name of names) {
    const id = uniqueRecordingCameraId(name, used);
    assert.match(id, /^[a-z0-9](?:[a-z0-9-]{0,18}[a-z0-9])?$/);
    assert.equal(used.has(id), false);
    used.add(id);
  }
  assert.equal(used.size, names.length + 2);
});

test("invalid or ambiguous folders fail before creating an upload", async () => {
  await assert.rejects(
    inspectFolder([file("folder/gt.txt")], limits),
    /JPEG or PNG/,
  );
  for (const metadata of [
    "[Sequence]\nframeRate=0",
    "[Sequence]\nframeRate=Infinity",
    "[Sequence]\nframeRate=241",
    "[Other]\nframeRate=30",
  ]) {
    await assert.rejects(
      inspectFolder(
        [file("folder/1.jpg"), file("folder/seqinfo.ini", metadata)],
        limits,
      ),
      /folder: .*valid.*frameRate/,
    );
  }
  await assert.rejects(
    inspectFolder(
      [
        file("folder/img1/1.jpg"),
        file("folder/seqinfo.ini"),
        file("folder/img1/seqinfo.ini"),
      ],
      limits,
    ),
    /folder\/img1: .*more than one/,
  );
});

test("limits apply per sequence rather than rejecting a valid multi-sequence dataset", async () => {
  const selectedLimits = { ...limits, max_frames: 1, max_upload_bytes: 5 };
  const folders = await inspectFolder(
    [file("dataset/one/1.jpg"), file("dataset/two/1.jpg")],
    selectedLimits,
  );
  assert.equal(folders.length, 2);
  assert.equal(
    folders.reduce((total, folder) => total + folder.totalBytes, 0),
    10,
  );
  await assert.rejects(
    inspectFolder(
      [
        file("dataset/one/1.jpg"),
        file("dataset/two/1.jpg"),
        file("dataset/two/2.jpg"),
      ],
      selectedLimits,
    ),
    /dataset\/two: .*too many frames/,
  );
  await assert.rejects(
    inspectFolder(
      [file("dataset/one/1.jpg"), file("dataset/two/1.jpg", "123456")],
      selectedLimits,
    ),
    /dataset\/two: .*upload limit/,
  );
});

test("metadata limits are checked before reading its content", async () => {
  const metadata = file(
    "dataset/sequence/seqinfo.ini",
    "x".repeat(64 * 1024 + 1),
  );
  metadata.text = () => {
    throw new Error("must not read oversized metadata");
  };
  await assert.rejects(
    inspectFolder([file("dataset/sequence/img1/1.jpg"), metadata], {
      ...limits,
      max_file_bytes: 100_000,
      max_upload_bytes: 100_000,
    }),
    /dataset\/sequence\/img1: seqinfo\.ini must be at most 64 KB/,
  );
});

test("frame count, per-file and upload limits apply before reading or sending data", async () => {
  await assert.rejects(
    inspectFolder([file("x/1.jpg"), file("x/2.jpg")], {
      ...limits,
      max_frames: 1,
    }),
    /too many frames/,
  );
  await assert.rejects(
    inspectFolder([file("x/1.jpg", "123456")], {
      ...limits,
      max_file_bytes: 5,
    }),
    /Each file/,
  );
  await assert.rejects(
    inspectFolder([file("x/1.jpg"), file("x/2.jpg")], {
      ...limits,
      max_upload_bytes: 9,
    }),
    /upload limit/,
  );
});
