const CITATION_PATTERN = /\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]/g;

/**
 * Split answer prose into plain-text and validated citation segments.
 * Only numbers present in `validNumbers` become clickable citation markers.
 */
export function parseAnswerSegments(answerText, validNumbers = []) {
  if (typeof answerText !== "string" || !answerText) {
    return [];
  }

  const allowed = new Set(
    validNumbers
      .map((n) => Number(n))
      .filter((n) => Number.isInteger(n) && n > 0)
  );

  const segments = [];
  let lastIndex = 0;

  CITATION_PATTERN.lastIndex = 0;
  let match = CITATION_PATTERN.exec(answerText);

  while (match !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: "text",
        value: answerText.slice(lastIndex, match.index),
      });
    }

    const parsedNums = match[1]
      .split(",")
      .map((part) => Number(part.trim()))
      .filter((num) => allowed.has(num));

    if (parsedNums.length > 0) {
      const uniqueNums = Array.from(new Set(parsedNums));
      segments.push({
        type: "citations",
        numbers: uniqueNums,
      });
    } else {
      segments.push({
        type: "text",
        value: match[0],
      });
    }

    lastIndex = match.index + match[0].length;
    match = CITATION_PATTERN.exec(answerText);
  }

  if (lastIndex < answerText.length) {
    segments.push({
      type: "text",
      value: answerText.slice(lastIndex),
    });
  }

  return segments;
}

/**
 * Map a backend `/api/assistant/status` payload (or network failure)
 * into a concise UI descriptor without exposing internal paths or secrets.
 */
export function classifyAssistantStatus({ status, error, loading }) {
  if (loading) {
    return {
      key: "loading",
      label: "Checking status...",
      badgeVariant: "neutral",
      bannerTitle: "",
      bannerMessage: "",
    };
  }

  if (error || !status) {
    return {
      key: "backend_unavailable",
      label: "Backend Unavailable",
      badgeVariant: "danger",
      bannerTitle: "Research Assistant backend is unreachable",
      bannerMessage:
        error?.message ||
        "Cannot reach the backend server. Start the backend API to check assistant and search readiness.",
    };
  }

  if (status.rag_available && status.status === "ready") {
    return {
      key: "ready",
      label: "Ready",
      badgeVariant: "success",
      bannerTitle: "",
      bannerMessage: "",
    };
  }

  if (!status.groq_configured || status.status === "groq_not_configured") {
    return {
      key: "groq_not_configured",
      label: "Service Unavailable",
      badgeVariant: "warning",
      bannerTitle: "Assistant service is not configured",
      bannerMessage:
        "Add a valid API key to the backend environment and restart the server before generating grounded answers.",
    };
  }

  if (!status.groq_sdk_installed || status.status === "groq_sdk_missing") {
    return {
      key: "groq_sdk_missing",
      label: "Service Unavailable",
      badgeVariant: "danger",
      bannerTitle: "Assistant dependency is missing",
      bannerMessage:
        "Install the required backend dependencies to enable answer generation.",
    };
  }

  if (
    !status.retrieval_dependencies?.retrieval_ready ||
    status.status === "retrieval_unavailable"
  ) {
    return {
      key: "retrieval_unavailable",
      label: "Retrieval Unavailable",
      badgeVariant: "warning",
      bannerTitle: "Document retrieval is not ready",
      bannerMessage:
        "Document indexing is not ready yet. Index at least one uploaded PDF before asking questions.",
    };
  }

  return {
    key: "unavailable",
    label: "Unavailable",
    badgeVariant: "warning",
    bannerTitle: "Research Assistant is currently unavailable",
    bannerMessage:
      "Check backend configuration and retrieval index readiness, then refresh status.",
  };
}

/**
 * Classify an error returned by `POST /api/assistant/ask` into a UI state key.
 */
export function classifyAskError(error) {
  const code = error?.code || "";
  if (code === "NETWORK_ERROR" || error?.status === 0) {
    return {
      stateKey: "backend_unavailable",
      title: "Backend Unavailable",
      message:
        error?.message ||
        "Cannot reach the Flask backend server. Confirm it is running and try again.",
    };
  }
  if (code === "GROQ_NOT_CONFIGURED" || code === "GROQ_SDK_MISSING") {
    return {
      stateKey: "groq_not_configured",
      title: "Assistant Not Configured",
      message:
        error?.message ||
        "Assistant service credentials are not configured on the backend server.",
    };
  }
  if (
    code === "SUPABASE_NOT_CONFIGURED" ||
    code === "HYBRID_SEARCH_UNAVAILABLE" ||
    code === "RETRIEVAL_UNAVAILABLE"
  ) {
    return {
      stateKey: "retrieval_unavailable",
      title: "Retrieval Unavailable",
      message:
        error?.message ||
        "Document retrieval is unavailable. Ensure documents are indexed and ready.",
    };
  }
  if (code === "GROQ_RATE_LIMITED") {
    return {
      stateKey: "error",
      title: "Rate Limit Reached",
      message:
        error?.message ||
        "The service rate limit was reached. Wait briefly and try again.",
    };
  }
  if (code === "GROQ_TIMEOUT") {
    return {
      stateKey: "error",
      title: "Request Timed Out",
      message:
        error?.message ||
        "The request timed out. Please try your question again.",
    };
  }
  return {
    stateKey: "error",
    title: "Unable to Generate Answer",
    message:
      error?.message || "An unexpected error occurred while processing your question.",
  };
}

/**
 * Format a citation's page range without inventing missing values.
 */
export function formatCitationPages(pageStart, pageEnd) {
  const hasStart = pageStart !== null && pageStart !== undefined && pageStart !== "";
  const hasEnd = pageEnd !== null && pageEnd !== undefined && pageEnd !== "";

  if (!hasStart && !hasEnd) return "Page unavailable";
  if (hasStart && (!hasEnd || Number(pageStart) === Number(pageEnd))) {
    return `Page ${pageStart}`;
  }
  if (!hasStart && hasEnd) return `Page ${pageEnd}`;
  return `Pages ${pageStart}–${pageEnd}`;
}

/**
 * Format retrieval source indicator from backend response.
 */
export function formatCitationSource(source) {
  if (source === "both") return { label: "Hybrid Match", variant: "blue" };
  if (source === "semantic") return { label: "Semantic", variant: "neutral" };
  if (source === "keyword") return { label: "Keyword", variant: "neutral" };
  return null;
}
