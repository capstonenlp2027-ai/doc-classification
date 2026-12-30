import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  BookOpenCheck,
  Bot,
  CheckCircle2,
  Database,
  Filter,
  Info,
  Loader2,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  XCircle,
} from "lucide-react";
import Card from "../components/common/Card";
import Badge from "../components/common/Badge";
import AnswerWithCitations from "../components/rag/AnswerWithCitations";
import CitationCard from "../components/rag/CitationCard";
import {
  DEFAULT_TOP_K,
  MAX_QUESTION_CHARS,
  askResearchAssistant,
  fetchAssistantStatus,
} from "../services/assistantService";
import { fetchDocuments } from "../services/documentService";
import {
  classifyAskError,
  classifyAssistantStatus,
} from "../utils/assistantHelpers";

const TOP_K_OPTIONS = [3, 5, 8, 10];

export default function AssistantPage() {
  // Backend readiness status
  const [statusData, setStatusData] = useState(null);
  const [statusError, setStatusError] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);

  // Optional filter options loaded from existing endpoints when available
  const [availableDocs, setAvailableDocs] = useState([]);

  // Composer state
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(DEFAULT_TOP_K);
  const [documentId, setDocumentId] = useState("");
  const [validationError, setValidationError] = useState("");

  // Single-turn submission & result state
  const [submitting, setSubmitting] = useState(false);
  const submittingRef = useRef(false);
  const textareaRef = useRef(null);

  const [viewState, setViewState] = useState("initial");
  // viewState: "initial" | "loading" | "answered" | "insufficient_evidence" | "backend_unavailable" | "groq_not_configured" | "retrieval_unavailable" | "error"
  const [submittedQuestion, setSubmittedQuestion] = useState("");
  const [responseData, setResponseData] = useState(null);
  const [errorInfo, setErrorInfo] = useState(null);
  const [activeCitation, setActiveCitation] = useState(null);

  const loadStatus = useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const res = await fetchAssistantStatus();
      setStatusData(res?.data || null);
    } catch (err) {
      setStatusData(null);
      setStatusError(err);
    } finally {
      setStatusLoading(false);
    }
  }, []);

  const loadFilterOptions = useCallback(async () => {
    try {
      const docsRes = await fetchDocuments();
      setAvailableDocs(docsRes?.data?.documents || []);
    } catch {
      // Optional filters fail quietly when backend isn't reachable
    }
  }, []);

  useEffect(() => {
    loadStatus();
    loadFilterOptions();
  }, [loadStatus, loadFilterOptions]);

  const statusMeta = classifyAssistantStatus({
    status: statusData,
    error: statusError,
    loading: statusLoading,
  });

  const deps = statusData?.retrieval_dependencies || {};
  const trimmedLength = question.trim().length;
  const isOverLimit = question.length > MAX_QUESTION_CHARS;
  const canSubmit = !submitting && trimmedLength > 0 && !isOverLimit;

  const submitQuestion = async () => {
    if (submittingRef.current) return;

    const cleaned = question.trim();
    if (!cleaned) {
      setValidationError("Please enter a research question before submitting.");
      return;
    }
    if (question.length > MAX_QUESTION_CHARS) {
      setValidationError(
        `Question exceeds the ${MAX_QUESTION_CHARS.toLocaleString()}-character limit.`
      );
      return;
    }

    setValidationError("");
    setErrorInfo(null);
    setActiveCitation(null);
    setSubmittedQuestion(cleaned);
    setResponseData(null);
    setSubmitting(true);
    submittingRef.current = true;
    setViewState("loading");

    try {
      const res = await askResearchAssistant({
        question: cleaned,
        topK,
        filters: { documentId },
      });
      const data = res?.data || {};
      setResponseData(data);

      if (data.response_status === "insufficient_evidence") {
        setViewState("insufficient_evidence");
      } else {
        setViewState("answered");
      }
    } catch (err) {
      const classified = classifyAskError(err);
      setErrorInfo(classified);
      setViewState(classified.stateKey);
    } finally {
      setSubmitting(false);
      submittingRef.current = false;
    }
  };

  const handleFormSubmit = (e) => {
    e.preventDefault();
    submitQuestion();
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSubmit) {
        submitQuestion();
      }
    }
  };

  const handleClear = () => {
    if (submittingRef.current) return;
    setQuestion("");
    setValidationError("");
    setErrorInfo(null);
    setResponseData(null);
    setSubmittedQuestion("");
    setActiveCitation(null);
    setViewState("initial");
    textareaRef.current?.focus();
  };

  const handleCitationClick = (citationNumber) => {
    setActiveCitation(citationNumber);
    const el = document.getElementById(`citation-${citationNumber}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const hasFiltersActive = Boolean(documentId);

  return (
    <div className="flex flex-col gap-5">
      {/* Clean Assistant Header */}
      <Card padding="p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#0284C7] text-white">
              <Bot className="h-4 w-4" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Research Assistant
                </h2>
                <Badge variant={statusMeta.badgeVariant}>
                  {statusMeta.label}
                </Badge>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Ask questions and receive answers grounded in your uploaded PDFs with page citations
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={loadStatus}
            disabled={statusLoading}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${statusLoading ? "animate-spin" : ""}`}
            />
            Refresh
          </button>
        </div>

        {!statusLoading && statusMeta.bannerTitle && (
          <div
            className={`mt-3 flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs ${
              statusMeta.badgeVariant === "danger"
                ? "border-rose-200 bg-rose-50 text-rose-800"
                : "border-amber-200 bg-amber-50 text-amber-900"
            }`}
          >
            {statusMeta.badgeVariant === "danger" ? (
              <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            ) : (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            )}
            <div>
              <p className="font-semibold">{statusMeta.bannerTitle}</p>
              <p className="mt-0.5 leading-relaxed opacity-90">
                {statusMeta.bannerMessage}
              </p>
            </div>
          </div>
        )}
      </Card>

      {/* Main single-turn question composer */}
      <Card padding="p-5">
        <form onSubmit={handleFormSubmit} className="space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <label
                htmlFor="research-question-input"
                className="block text-sm font-semibold text-slate-900"
              >
                Ask a research question
              </label>
              <p className="mt-0.5 text-xs text-slate-500">
                Press <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px]">Enter</kbd> to submit or{" "}
                <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px]">Shift+Enter</kbd> for a new line.
                Each query is answered independently from your indexed documents.
              </p>
            </div>

            {/* Compact retrieval options & optional filters */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500">
                <Filter className="h-3.5 w-3.5" />
                Filters
              </span>

              <label className="sr-only" htmlFor="assistant-topk-select">
                Top-K passages
              </label>
              <select
                id="assistant-topk-select"
                value={topK}
                disabled={submitting}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:opacity-60"
              >
                {TOP_K_OPTIONS.map((k) => (
                  <option key={k} value={k}>
                    Top {k} passages
                  </option>
                ))}
              </select>

              <label className="sr-only" htmlFor="assistant-document-filter">
                Filter by document
              </label>
              <select
                id="assistant-document-filter"
                value={documentId}
                disabled={submitting || availableDocs.length === 0}
                onChange={(e) => setDocumentId(e.target.value)}
                className="max-w-[200px] rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100 disabled:cursor-not-allowed disabled:bg-slate-50 disabled:text-slate-400"
              >
                <option value="">
                  {availableDocs.length > 0
                    ? "All documents"
                    : "All documents (none loaded)"}
                </option>
                {availableDocs.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.title || doc.filename}
                  </option>
                ))}
              </select>

              {hasFiltersActive && (
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => {
                    setDocumentId("");
                  }}
                  className="text-[11px] font-medium text-[#0284C7] hover:underline disabled:opacity-50"
                >
                  Reset filters
                </button>
              )}
            </div>
          </div>

          <textarea
            id="research-question-input"
            ref={textareaRef}
            rows={4}
            value={question}
            disabled={submitting}
            onChange={(e) => {
              setQuestion(e.target.value);
              if (validationError) setValidationError("");
            }}
            onKeyDown={handleKeyDown}
            placeholder="Example: What methods do the uploaded papers use to reduce overfitting in deep learning models?"
            className={`input-field resize-y leading-relaxed ${
              isOverLimit ? "border-rose-400 focus:border-rose-500 focus:ring-rose-100" : ""
            } disabled:cursor-not-allowed disabled:bg-slate-50`}
          />

          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3 text-xs">
              <span
                className={
                  isOverLimit ? "font-medium text-rose-600" : "text-slate-500"
                }
              >
                {question.length.toLocaleString()} / {MAX_QUESTION_CHARS.toLocaleString()} characters
              </span>
              {validationError && (
                <span className="inline-flex items-center gap-1 font-medium text-rose-600">
                  <AlertCircle className="h-3.5 w-3.5" />
                  {validationError}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {(question || viewState !== "initial") && (
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={submitting}
                  className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Clear
                </button>
              )}

              <button
                type="submit"
                disabled={!canSubmit}
                className="inline-flex h-9 items-center justify-center gap-1.5 rounded-lg bg-[#0284C7] px-4 text-xs font-semibold text-white shadow-sm transition hover:bg-[#0369A1] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Generating...
                  </>
                ) : (
                  <>
                    <Send className="h-3.5 w-3.5" />
                    Ask Assistant
                  </>
                )}
              </button>
            </div>
          </div>
        </form>
      </Card>

      {/* Response workspace */}
      {viewState === "initial" && (
        <Card padding="p-6">
          <div className="mx-auto flex max-w-2xl flex-col items-center text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-[#E0F2FE] text-[#0284C7] ring-1 ring-[#BAE6FD]">
              <Sparkles className="h-5 w-5" />
            </div>
            <h3 className="text-base font-semibold text-slate-900">
              Evidence-grounded answers from your research library
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
              Ask a question above to get clear, well-structured answers pulled
              directly from your indexed papers—complete with verified page
              citations.
            </p>

            <div className="mt-5 grid w-full gap-2 sm:grid-cols-3 text-left">
              <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3">
                <p className="text-[11px] font-semibold text-slate-800">
                  1. Smart Retrieval
                </p>
                <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500">
                  Finds the most relevant passages across your uploaded PDFs.
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3">
                <p className="text-[11px] font-semibold text-slate-800">
                  2. Grounded Answers
                </p>
                <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500">
                  Answers strictly from your retrieved passages without guessing.
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3">
                <p className="text-[11px] font-semibold text-slate-800">
                  3. Verified Citations
                </p>
                <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500">
                  Every inline citation links to an exact document title and page range.
                </p>
              </div>
            </div>

            <p className="mt-5 text-[11px] text-slate-500">
              Type any question about your uploaded and indexed documents in the
              input box above to get started.
            </p>
          </div>
        </Card>
      )}

      {viewState === "loading" && (
        <Card padding="p-8">
          <div className="flex flex-col items-center justify-center text-center">
            <Loader2 className="h-7 w-7 animate-spin text-[#0284C7]" />
            <h3 className="mt-3 text-sm font-semibold text-slate-900">
              Retrieving evidence and generating answer...
            </h3>
            <p className="mt-1 max-w-md text-xs text-slate-500">
              Searching your indexed papers and synthesizing a grounded answer
              with page citations.
            </p>
            {submittedQuestion && (
              <p className="mt-3 max-w-xl rounded-lg bg-slate-50 px-3 py-1.5 text-xs text-slate-600">
                &ldquo;{submittedQuestion}&rdquo;
              </p>
            )}
          </div>
        </Card>
      )}

      {viewState === "answered" && responseData && (
        <div className="space-y-4">
          <Card padding="p-5">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3">
              <div className="min-w-0 flex-1">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  Question
                </p>
                <p className="mt-0.5 text-sm font-medium text-slate-900">
                  {submittedQuestion}
                </p>
              </div>
              <Badge variant="success">
                <CheckCircle2 className="h-3 w-3" />
                Answered
              </Badge>
            </div>

            <div className="mt-4 space-y-3">
              <div className="flex items-center gap-2">
                <BookOpenCheck className="h-4 w-4 text-blue-700" />
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Grounded Answer
                </h3>
              </div>

              <AnswerWithCitations
                answer={responseData.answer}
                citations={responseData.citations || []}
                activeCitation={activeCitation}
                onCitationClick={handleCitationClick}
              />
            </div>

            {/* Metadata strip */}
            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 text-[11px] text-slate-500">
              <Badge variant="blue">
                {responseData.retrieval_method === "hybrid_rrf"
                  ? "Hybrid Search"
                  : responseData.retrieval_method}
              </Badge>
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-600">
                <Database className="h-3 w-3" />
                {responseData.retrieved_chunk_count ?? 0} source{" "}
                {(responseData.retrieved_chunk_count ?? 0) === 1
                  ? "passage"
                  : "passages"}
              </span>
              {typeof responseData.latency_ms === "number" && (
                <span className="font-mono text-slate-500">
                  {responseData.latency_ms.toFixed(0)} ms
                </span>
              )}
              {responseData.partial_retrieval && (
                <Badge variant="warning">Partial retrieval</Badge>
              )}
              {responseData.unsupported_citations_removed > 0 && (
                <Badge variant="warning">
                  {responseData.unsupported_citations_removed} unsupported{" "}
                  {responseData.unsupported_citations_removed === 1
                    ? "marker"
                    : "markers"}{" "}
                  removed
                </Badge>
              )}
            </div>
          </Card>

          {/* Source citations */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between px-0.5">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Source Citations ({responseData.citations?.length || 0})
              </h3>
              {responseData.citations?.length > 0 && (
                <p className="text-[11px] text-slate-400">
                  Click any inline citation marker above to highlight its source card
                </p>
              )}
            </div>

            {responseData.citations?.length > 0 ? (
              <div className="grid gap-3 md:grid-cols-2">
                {responseData.citations.map((cit) => (
                  <CitationCard
                    key={cit.chunk_id || cit.citation_number}
                    id={`citation-${cit.citation_number}`}
                    citation={cit}
                    highlighted={activeCitation === cit.citation_number}
                  />
                ))}
              </div>
            ) : (
              <Card padding="p-4">
                <p className="text-xs text-slate-500">
                  No source citation records were returned with this response.
                </p>
              </Card>
            )}
          </div>
        </div>
      )}

      {viewState === "insufficient_evidence" && (
        <Card padding="p-6">
          <div className="flex items-start gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-50 text-amber-700 ring-1 ring-amber-200">
              <Info className="h-4 w-4" />
            </div>
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  Insufficient evidence in indexed documents
                </h3>
                <Badge variant="warning">No Answer Generated</Badge>
              </div>
              <p className="text-xs leading-relaxed text-slate-600">
                {responseData?.answer ||
                  "The available indexed documents do not contain enough relevant information to answer this question."}
              </p>
              <p className="text-xs text-slate-500">
                Try rephrasing your question, removing document or category
                filters, or indexing more relevant PDFs. No unsupported answer
                was generated.
              </p>
              {submittedQuestion && (
                <p className="pt-1 text-[11px] text-slate-400">
                  Question: &ldquo;{submittedQuestion}&rdquo;
                </p>
              )}
            </div>
          </div>
        </Card>
      )}

      {(viewState === "backend_unavailable" ||
        viewState === "groq_not_configured" ||
        viewState === "retrieval_unavailable" ||
        viewState === "error") &&
        errorInfo && (
          <Card padding="p-6">
            <div className="flex items-start gap-3">
              <div
                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ring-1 ${
                  viewState === "groq_not_configured" ||
                  viewState === "retrieval_unavailable"
                    ? "bg-amber-50 text-amber-700 ring-amber-200"
                    : "bg-rose-50 text-rose-700 ring-rose-200"
                }`}
              >
                {viewState === "groq_not_configured" ||
                viewState === "retrieval_unavailable" ? (
                  <AlertTriangle className="h-4 w-4" />
                ) : (
                  <XCircle className="h-4 w-4" />
                )}
              </div>
              <div className="min-w-0 flex-1 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">
                    {errorInfo.title}
                  </h3>
                  <Badge
                    variant={
                      viewState === "groq_not_configured" ||
                      viewState === "retrieval_unavailable"
                        ? "warning"
                        : "danger"
                    }
                  >
                    {viewState.replace(/_/g, " ")}
                  </Badge>
                </div>
                <p className="text-xs leading-relaxed text-slate-600">
                  {errorInfo.message}
                </p>
                <div className="pt-2">
                  <button
                    type="button"
                    onClick={loadStatus}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Re-check Assistant Status
                  </button>
                </div>
              </div>
            </div>
          </Card>
        )}
    </div>
  );
}

function StatusChip({ label, ready, loading, unknown }) {
  if (loading) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-500">
        {label}: ...
      </span>
    );
  }
  if (unknown) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-500">
        <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
        {label}
      </span>
    );
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
        ready
          ? "bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-200/80"
          : "bg-slate-100 text-slate-600 ring-1 ring-inset ring-slate-200"
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          ready ? "bg-emerald-500" : "bg-amber-500"
        }`}
      />
      {label}
    </span>
  );
}
