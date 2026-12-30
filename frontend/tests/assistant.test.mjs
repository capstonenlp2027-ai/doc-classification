import test from "node:test";
import assert from "node:assert/strict";

import {
  classifyAskError,
  classifyAssistantStatus,
  formatCitationPages,
  formatCitationSource,
  parseAnswerSegments,
} from "../src/utils/assistantHelpers.js";

// Re-test payload construction directly using the same contract rules
// (assistantService.js imports Vite-specific `import.meta.env` via api.js).
function buildAskPayload({ question, topK = 5, filters = {} }) {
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

test("classifyAssistantStatus handles loading, unreachable, unconfigured, retrieval unavailable, and ready", () => {
  assert.equal(classifyAssistantStatus({ loading: true }).key, "loading");

  const offline = classifyAssistantStatus({
    status: null,
    error: { code: "NETWORK_ERROR", message: "Backend down" },
    loading: false,
  });
  assert.equal(offline.key, "backend_unavailable");
  assert.equal(offline.badgeVariant, "danger");

  const noGroq = classifyAssistantStatus({
    status: {
      groq_configured: false,
      groq_sdk_installed: true,
      rag_available: false,
      status: "groq_not_configured",
      retrieval_dependencies: { retrieval_ready: false },
    },
    loading: false,
  });
  assert.equal(noGroq.key, "groq_not_configured");
  assert.equal(noGroq.badgeVariant, "warning");

  const noRetrieval = classifyAssistantStatus({
    status: {
      groq_configured: true,
      groq_sdk_installed: true,
      rag_available: false,
      status: "retrieval_unavailable",
      retrieval_dependencies: { retrieval_ready: false },
    },
    loading: false,
  });
  assert.equal(noRetrieval.key, "retrieval_unavailable");

  const ready = classifyAssistantStatus({
    status: {
      groq_configured: true,
      groq_sdk_installed: true,
      rag_available: true,
      status: "ready",
      retrieval_dependencies: { retrieval_ready: true },
    },
    loading: false,
  });
  assert.equal(ready.key, "ready");
  assert.equal(ready.badgeVariant, "success");
  assert.equal(ready.bannerTitle, "");
});

test("parseAnswerSegments only turns valid citation numbers into citation buttons", () => {
  const segments = parseAnswerSegments(
    "CNNs work well [1]. Combined evidence [1, 2]. Unsupported [9] stays plain text.",
    [1, 2]
  );

  const citationSegments = segments.filter((s) => s.type === "citations");
  assert.equal(citationSegments.length, 2);
  assert.deepEqual(citationSegments[0].numbers, [1]);
  assert.deepEqual(citationSegments[1].numbers, [1, 2]);

  const textCombined = segments
    .filter((s) => s.type === "text")
    .map((s) => s.value)
    .join("");
  assert.ok(textCombined.includes("[9]"));
});

test("parseAnswerSegments handles mixed valid/invalid group and empty input", () => {
  assert.deepEqual(parseAnswerSegments("", [1]), []);
  const segments = parseAnswerSegments("Claim [2, 99].", [1, 2]);
  const citationSegments = segments.filter((s) => s.type === "citations");
  assert.deepEqual(citationSegments[0].numbers, [2]);
});

test("classifyAskError maps backend and network errors to expected UI states", () => {
  assert.equal(
    classifyAskError({ code: "NETWORK_ERROR", status: 0 }).stateKey,
    "backend_unavailable"
  );
  assert.equal(
    classifyAskError({ code: "GROQ_NOT_CONFIGURED", status: 503 }).stateKey,
    "groq_not_configured"
  );
  assert.equal(
    classifyAskError({ code: "SUPABASE_NOT_CONFIGURED", status: 503 }).stateKey,
    "retrieval_unavailable"
  );
  assert.equal(
    classifyAskError({ code: "RETRIEVAL_UNAVAILABLE", status: 503 }).stateKey,
    "retrieval_unavailable"
  );
  assert.equal(
    classifyAskError({ code: "GROQ_RATE_LIMITED", status: 429 }).title,
    "Rate Limit Reached"
  );
  assert.equal(
    classifyAskError({ code: "GROQ_TIMEOUT", status: 504 }).title,
    "Request Timed Out"
  );
});

test("formatCitationPages and formatCitationSource format real metadata without inventing values", () => {
  assert.equal(formatCitationPages(4, 4), "Page 4");
  assert.equal(formatCitationPages(4, 6), "Pages 4–6");
  assert.equal(formatCitationPages(3, null), "Page 3");
  assert.equal(formatCitationPages(null, null), "Page unavailable");

  assert.deepEqual(formatCitationSource("both"), {
    label: "Hybrid Match",
    variant: "blue",
  });
  assert.deepEqual(formatCitationSource("semantic"), {
    label: "Semantic",
    variant: "neutral",
  });
  assert.deepEqual(formatCitationSource("keyword"), {
    label: "Keyword",
    variant: "neutral",
  });
  assert.equal(formatCitationSource(null), null);
});

test("buildAskPayload trims question and includes filters only when selected", () => {
  assert.deepEqual(buildAskPayload({ question: "  What is RRF?  ", topK: 5 }), {
    question: "What is RRF?",
    top_k: 5,
  });

  assert.deepEqual(
    buildAskPayload({
      question: "Explain U-Net",
      topK: 8,
      filters: { documentId: "doc-123", category: "" },
    }),
    {
      question: "Explain U-Net",
      top_k: 8,
      filters: { document_id: "doc-123", category: null },
    }
  );
});
