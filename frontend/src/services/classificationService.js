import { API_BASE_URL, apiRequest } from "./api";

export const MAX_ABSTRACT_CHARS = 20000;

export function fetchClassificationModelStatus() {
  return apiRequest("/classification/model-status", { method: "GET" });
}

export function fetchClassificationCategories() {
  return apiRequest("/classification/categories", { method: "GET" });
}

export function predictAbstractCategory(abstract) {
  return apiRequest("/classification/predict", {
    method: "POST",
    body: JSON.stringify({ abstract }),
  });
}

export function fetchEvaluationReport() {
  return apiRequest("/classification/evaluation-report", { method: "GET" });
}

export function fetchMisclassifiedSamples() {
  return apiRequest("/classification/misclassified-samples", { method: "GET" });
}

export function getConfusionMatrixImageUrl() {
  return `${API_BASE_URL}/classification/confusion-matrix.png`;
}
