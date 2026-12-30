import { apiRequest } from "./api";

// Semantic (FAISS + E5)
export function fetchSearchIndexStatus() {
  return apiRequest("/search/index-status", { method: "GET" });
}

export function rebuildSearchIndex() {
  return apiRequest("/search/rebuild-index", { method: "POST" });
}

export function runSemanticSearch({
  query,
  topK = 5,
  documentId = "",
  categoryId = "",
}) {
  const payload = {
    query,
    top_k: Number(topK),
  };
  if (documentId) payload.document_id = documentId;
  if (categoryId) payload.category_id = categoryId;

  return apiRequest("/search/semantic", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// Keyword (BM25Okapi)
export function fetchBm25IndexStatus() {
  return apiRequest("/search/bm25-index-status", { method: "GET" });
}

export function rebuildBm25Index() {
  return apiRequest("/search/rebuild-bm25-index", { method: "POST" });
}

export function runKeywordSearch({
  query,
  topK = 5,
  documentId = "",
  categoryId = "",
}) {
  const payload = {
    query,
    top_k: Number(topK),
  };
  if (documentId) payload.document_id = documentId;
  if (categoryId) payload.category_id = categoryId;

  return apiRequest("/search/keyword", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

// Hybrid (FAISS + BM25 fusion: RRF or Weighted)
export function runHybridSearch({
  query,
  topK = 5,
  strategy = "rrf",
  semanticWeight = 0.5,
  keywordWeight = 0.5,
  documentId = "",
  categoryId = "",
}) {
  const payload = {
    query,
    top_k: Number(topK),
    strategy,
  };
  if (strategy === "weighted") {
    payload.semantic_weight = Number(semanticWeight);
    payload.keyword_weight = Number(keywordWeight);
  }
  if (documentId) payload.document_id = documentId;
  if (categoryId) payload.category_id = categoryId;

  return apiRequest("/search/hybrid", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
