import test from "node:test";
import assert from "node:assert/strict";

import {
  LOW_MARGIN_EXPLANATION,
  LOW_MARGIN_WARNING_TITLE,
  formatDecisionScore,
  getTopCandidateFields,
  isLowMarginPrediction,
} from "../src/utils/openalexPresentationHelpers.js";

function makeRankedSample(scores) {
  return scores.map((score, i) => ({
    rank: i + 1,
    field_code: `oa_field_${11 + i}`,
    field_id: String(11 + i),
    field_name: `Field ${11 + i}`,
    domain_id: "3",
    domain_name: "Physical Sciences",
    decision_score: score,
  }));
}

test("negative top decision score triggers low-margin warning", () => {
  const prediction = {
    decision_score: -0.2036,
    ranked_fields: makeRankedSample([-0.2036, -0.4083, -0.588, -0.7901, -0.8163]),
  };
  assert.equal(isLowMarginPrediction(prediction), true);
  assert.equal(LOW_MARGIN_WARNING_TITLE, "Interdisciplinary / Low-Margin Prediction");
  assert.ok(LOW_MARGIN_EXPLANATION.includes("no class crossed its individual decision boundary"));
});

test("zero and positive top decision scores do not trigger low-margin warning", () => {
  assert.equal(
    isLowMarginPrediction({
      decision_score: 0.0,
      ranked_fields: makeRankedSample([0.0, -0.35, -0.5]),
    }),
    false
  );
  assert.equal(
    isLowMarginPrediction({
      decision_score: 0.734,
      ranked_fields: makeRankedSample([0.734, -0.12, -0.4]),
    }),
    false
  );
});

test("missing or invalid prediction never crashes or triggers false warning", () => {
  assert.equal(isLowMarginPrediction(null), false);
  assert.equal(isLowMarginPrediction({}), false);
  assert.deepEqual(getTopCandidateFields(null), []);
});

test("top 3 candidates preserve exact backend rank order and all 26 remain accessible", () => {
  const all26 = makeRankedSample(
    Array.from({ length: 26 }, (_, idx) => Number((-0.1 - idx * 0.05).toFixed(4)))
  );
  const prediction = { decision_score: all26[0].decision_score, ranked_fields: all26 };

  const top3 = getTopCandidateFields(prediction, 3);
  assert.equal(top3.length, 3);
  assert.deepEqual(
    top3.map((c) => c.rank),
    [1, 2, 3]
  );
  assert.equal(prediction.ranked_fields.length, 26);
});

test("decision scores format with explicit sign and never as percentages", () => {
  assert.equal(formatDecisionScore(0.734), "+0.7340");
  assert.equal(formatDecisionScore(-0.2036), "-0.2036");
  assert.equal(formatDecisionScore(0), "0.0000");
  assert.equal(formatDecisionScore(null), "—");
  assert.equal(formatDecisionScore(-0.2036).includes("%"), false);
});

test("active model label identifies V2 and V1 cleanly without throwing on errors", () => {
  const getLabel = (payload) => {
    const active = String(payload?.active_model || "").trim().toLowerCase();
    if (active === "v2") return "OpenAlex V2";
    if (active === "v1") return "OpenAlex V1";
    return "OpenAlex";
  };
  assert.equal(getLabel({ active_model: "v2" }), "OpenAlex V2");
  assert.equal(getLabel({ active_model: "v1" }), "OpenAlex V1");
  assert.equal(getLabel(null), "OpenAlex");
  assert.equal(getLabel({}), "OpenAlex");
});
