import { strict as assert } from "node:assert";
import { test } from "node:test";
import { inspectFolder, recordingCameraId } from "./recordings.ts";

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
  const folder = await inspectFolder(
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
  const folder = await inspectFolder([file("North Entrance/001.JPG")], limits);
  assert.equal(folder.name, "North Entrance");
  assert.equal(folder.fps, null);
  assert.equal(recordingCameraId(folder.name), "north-entrance");
  assert.equal(recordingCameraId("---"), "recording");
  assert.match(
    recordingCameraId("A very long recording name!"),
    /^[a-z0-9][a-z0-9-]{0,18}[a-z0-9]$/,
  );
});

test("invalid or ambiguous folders fail before creating an upload", async () => {
  await assert.rejects(
    inspectFolder([file("folder/gt.txt")], limits),
    /JPEG or PNG/,
  );
  await assert.rejects(
    inspectFolder(
      [file("dataset/one/img1/1.jpg"), file("dataset/two/img1/1.jpg")],
      limits,
    ),
    /one sequence/,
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
      /valid.*frameRate/,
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
    /more than one/,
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
