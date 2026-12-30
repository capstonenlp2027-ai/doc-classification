import { apiRequest } from "./api";

export const MAX_QUESTION_CHARS = 2000;
export const DEFAULT_TOP_K = 5;
export const MAX_TOP_K = 10;

export function buildAskPayload({ question, topK = DEFAULT_TOP_K, filters = {} }) {
  const payload = {
    question: typeof question === "string" ? question.trim() : "",
    top_k: Number(topK),
  };

  const docId = typeof filters?.documentId === "string" ? filters.documentId.trim() : "";
  const category = typeof filters?.category === "string" ? filters.category.trim() : "";

  if (docId || category) {
    payload.filters = {
      document_id: docId || null,
      category: category || null,
    };
  }

  return payload;
}

export function fetchAssistantStatus() {
  return apiRequest("/assistant/status", { method: "GET" });
}

export function askResearchAssistant({
  question,
  topK = DEFAULT_TOP_K,
  filters = {},
}) {
  const payload = buildAskPayload({ question, topK, filters });

  return apiRequest("/assistant/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
