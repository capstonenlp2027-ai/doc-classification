export const LOW_MARGIN_WARNING_TITLE = "Interdisciplinary / Low-Margin Prediction";

export const LOW_MARGIN_EXPLANATION =
  "The highest-ranked field has a negative decision score, meaning no class crossed its individual decision boundary. This may occur with interdisciplinary or overlapping research topics. Consider the top-ranked candidate fields rather than treating the first prediction as certain.";

/**
 * Determine whether the prediction is low-margin based strictly on the
 * highest-ranked field's LinearSVC decision score (`< 0` triggers warning;
 * `>= 0` does not). Never alters scores or rankings.
 */
export function getTopDecisionScore(prediction) {
  if (!prediction || typeof prediction !== "object") return null;

  const ranked = Array.isArray(prediction.ranked_fields)
    ? prediction.ranked_fields
    : [];

  const firstScore = ranked[0]?.decision_score;
  if (typeof firstScore === "number" && Number.isFinite(firstScore)) {
    return firstScore;
  }

  if (
    typeof prediction.decision_score === "number" &&
    Number.isFinite(prediction.decision_score)
  ) {
    return prediction.decision_score;
  }

  return null;
}

export function isLowMarginPrediction(prediction) {
  const topScore = getTopDecisionScore(prediction);
  if (topScore === null) return false;
  return topScore < 0;
}

/**
 * Extract the top 3 candidate fields preserving backend rank order exactly.
 */
export function getTopCandidateFields(prediction, count = 3) {
  if (!prediction || typeof prediction !== "object") return [];
  const ranked = Array.isArray(prediction.ranked_fields)
    ? prediction.ranked_fields
    : [];
  return ranked.slice(0, Math.max(0, count));
}

/**
 * Format a signed LinearSVC decision score with 4 decimal places.
 * Never appends a percent sign or treats it as a probability.
 */
export function formatDecisionScore(score) {
  if (typeof score !== "number" || !Number.isFinite(score)) {
    return "—";
  }
  const fixed = score.toFixed(4);
  return score > 0 ? `+${fixed}` : fixed;
}
