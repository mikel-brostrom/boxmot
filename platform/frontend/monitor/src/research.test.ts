import assert from "node:assert/strict";
import test from "node:test";
import {
  activeResearchJob,
  matchingGroundTruth,
  researchLink,
  researchMaterializations,
  researchProgress,
  ResearchRequests,
} from "./research.ts";
import type { ResearchJob } from "./research.ts";
const job: ResearchJob = {
  id: "job-1",
  dataset_id: "dataset-1",
  kind: "materialize",
  state: "succeeded",
  created_at: "",
  settings: { split: "train", experiment: "mot17/ablation-yolox-lmbn" },
  progress: {},
  result: {},
};
test("MLflow links only accept credential-free absolute HTTP URLs", () => {
  assert.equal(
    researchLink("https://mlflow.example/#/experiments/1/runs/2"),
    "https://mlflow.example/#/experiments/1/runs/2",
  );
  for (const value of [
    "javascript:alert(1)",
    "data:text/html,test",
    "//mlflow.example",
    "/runs/1",
    "https://u:password@mlflow.example",
    null,
    {},
    "",
  ])
    assert.equal(researchLink(value), null);
});
test("materializations must match immutable dataset, split and experiment and have succeeded", () => {
  const candidates = [
    job,
    { ...job, id: "old", dataset_id: "dataset-0" },
    {
      ...job,
      id: "split",
      settings: { ...job.settings, split: "val" as const },
    },
    {
      ...job,
      id: "experiment",
      settings: { ...job.settings, experiment: "other" },
    },
    { ...job, id: "incomplete", state: "running" },
    { ...job, id: "eval", kind: "evaluate" as const },
  ];
  assert.deepEqual(
    researchMaterializations(
      candidates,
      "dataset-1",
      "train",
      job.settings.experiment,
    ).map((value) => value.id),
    ["job-1"],
  );
});
test("ground truth matches the complete sequence name and leaves ambiguities unresolved", () => {
  const paths = [
    "MOT17/train/MOT17-02/gt/gt.txt",
    "MOT17/train/MOT17-04/gt/gt.txt",
  ];
  assert.equal(matchingGroundTruth("MOT17-02", paths), paths[0]);
  assert.equal(matchingGroundTruth("mot17-02", paths), "");
  assert.equal(
    matchingGroundTruth("MOT17-02", [
      ...paths,
      "MOT17/test/MOT17-02/gt/gt.txt",
    ]),
    "",
  );
  assert.equal(matchingGroundTruth("MOT17-02", ["MOT17-02/det/gt.txt"]), "");
});
test("progress is bounded and indeterminate until worker provides a denominator", () => {
  assert.deepEqual(
    researchProgress({
      ...job,
      state: "running",
      progress: { completed: 3, total: 10, stage: "Tracking" },
    }),
    { value: 0.3, label: "Tracking · 30%" },
  );
  assert.equal(
    researchProgress({ ...job, progress: { fraction: 2 } }).value,
    1,
  );
  assert.equal(
    researchProgress({ ...job, progress: { fraction: -1 } }).value,
    0,
  );
  assert.equal(
    researchProgress({ ...job, progress: { fraction: NaN } }).value,
    null,
  );
  assert.equal(
    researchProgress({ ...job, progress: { current: 1, total: 0 } }).value,
    null,
  );
});
test("only queued, running and cancelling jobs reserve active controls", () => {
  for (const state of ["queued", "running", "cancelling"])
    assert.equal(activeResearchJob({ ...job, state }), true);
  for (const state of ["cancelled", "succeeded", "failed", "interrupted"])
    assert.equal(activeResearchJob({ ...job, state }), false);
});
test("uncertain submissions reuse their key; changed requests and explicit new runs do not", () => {
  const requests = new ResearchRequests();
  const body = { dataset_id: "dataset-1", kind: "materialize" };
  const key = requests.key("/jobs", body);
  assert.equal(requests.key("/jobs", { ...body }), key);
  assert.notEqual(
    requests.key("/jobs", { ...body, dataset_id: "dataset-2" }),
    key,
  );
  assert.notEqual(requests.key("/datasets", body), key);
  requests.complete("/jobs", body);
  assert.notEqual(requests.key("/jobs", body), key);
});
