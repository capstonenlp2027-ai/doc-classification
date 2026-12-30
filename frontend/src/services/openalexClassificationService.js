import { API_BASE_URL, apiRequest } from "./api";

export const MAX_OPENALEX_ABSTRACT_CHARS = 20000;

export function fetchOpenAlexModelStatus() {
  return apiRequest("/classification/openalex/model-status", { method: "GET" });
}

export function fetchOpenAlexFields() {
  return apiRequest("/classification/openalex/fields", { method: "GET" });
}

export function predictOpenAlexField(abstract) {
  return apiRequest("/classification/openalex/predict", {
    method: "POST",
    body: JSON.stringify({ abstract }),
  });
}

export function fetchOpenAlexEvaluationSummary() {
  return apiRequest("/classification/openalex/evaluation-summary", {
    method: "GET",
  });
}

export function fetchOpenAlexClassificationReport() {
  return apiRequest("/classification/openalex/classification-report", {
    method: "GET",
  });
}

export function getOpenAlexConfusionMatrixUrl() {
  return `${API_BASE_URL}/classification/openalex/confusion-matrix.png`;
}

export function getActiveOpenAlexModelLabel(payload) {
  const active = String(payload?.active_model || "").trim().toLowerCase();
  if (active === "v2") return "OpenAlex V2";
  if (active === "v1") return "OpenAlex V1";
  return "OpenAlex";
}
