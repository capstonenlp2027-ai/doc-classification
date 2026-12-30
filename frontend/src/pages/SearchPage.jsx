import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Database,
  Loader2,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Type,
} from "lucide-react";
import Card from "../components/common/Card";
import Badge from "../components/common/Badge";
import EmptyState from "../components/common/EmptyState";
import SearchResultCard from "../components/search/SearchResultCard";
import {
  fetchBm25IndexStatus,
  fetchSearchIndexStatus,
  rebuildBm25Index,
  rebuildSearchIndex,
  runHybridSearch,
  runKeywordSearch,
  runSemanticSearch,
} from "../services/searchService";
import { fetchDocuments } from "../services/documentService";

const SEARCH_MODES = [
  {
    id: "hybrid",
    label: "Hybrid",
    desc: "Best balance of meaning and exact terms",
    icon: SlidersHorizontal,
  },
  {
    id: "semantic",
    label: "Semantic",
    desc: "Find passages by concept and meaning",
    icon: Sparkles,
  },
  {
    id: "keyword",
    label: "Keyword",
    desc: "Match exact words, names, and phrases",
    icon: Type,
  },
];

function renderIndexBadge(status, loading, unit) {
  if (loading) return <Badge variant="neutral">Checking...</Badge>;
  if (!status) return <Badge variant="danger">Unreachable</Badge>;
  if (!status.initialized) return <Badge variant="warning">Not Initialized</Badge>;
  if (status.empty) return <Badge variant="warning">Empty (0)</Badge>;
  const count = unit === "vectors" ? status.vector_count : status.chunk_count;
  if (status.stale) return <Badge variant="warning">Stale ({count})</Badge>;
  return <Badge variant="success">Ready ({count})</Badge>;
}

export default function SearchPage() {
  const [mode, setMode] = useState("hybrid");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);

  // Hybrid fusion controls
  const [strategy, setStrategy] = useState("rrf");
  const [semanticWeight, setSemanticWeight] = useState(0.5);

  // Shared live filters
  const [documentId, setDocumentId] = useState("");
  const [availableDocs, setAvailableDocs] = useState([]);

  // Index statuses
  const [faissStatus, setFaissStatus] = useState(null);
  const [faissLoading, setFaissLoading] = useState(false);
  const [bm25Status, setBm25Status] = useState(null);
  const [bm25Loading, setBm25Loading] = useState(false);

  // Rebuild state
  const [rebuilding, setRebuilding] = useState(false);
  const [rebuildNotice, setRebuildNotice] = useState(null);

  // Separate live results per tab
  const [resultsByMode, setResultsByMode] = useState({
    hybrid: [],
    semantic: [],
    keyword: [],
  });
  const [metaByMode, setMetaByMode] = useState({
    hybrid: null,
    semantic: null,
    keyword: null,
  });
  const [hasSearchedByMode, setHasSearchedByMode] = useState({
    hybrid: false,
    semantic: false,
    keyword: false,
  });
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");

  const activeResults = resultsByMode[mode] || [];
  const activeMeta = metaByMode[mode];
  const activeHasSearched = hasSearchedByMode[mode];

  const loadFaissStatus = useCallback(async () => {
    setFaissLoading(true);
    try {
      const res = await fetchSearchIndexStatus();
      setFaissStatus(res.data || null);
    } catch {
      setFaissStatus(null);
    } finally {
      setFaissLoading(false);
    }
  }, []);

  const loadBm25Status = useCallback(async () => {
    setBm25Loading(true);
    try {
      const res = await fetchBm25IndexStatus();
      setBm25Status(res.data || null);
    } catch {
      setBm25Status(null);
    } finally {
      setBm25Loading(false);
    }
  }, []);

  const loadFilterOptions = useCallback(async () => {
    try {
      const docsRes = await fetchDocuments();
      setAvailableDocs(docsRes.data?.documents || []);
    } catch {
      // Optional filters fail quietly when Supabase isn't configured yet
    }
  }, []);

  useEffect(() => {
    loadFaissStatus();
    loadBm25Status();
    loadFilterOptions();
  }, [loadFaissStatus, loadBm25Status, loadFilterOptions]);

  const handleRebuildIndexes = async () => {
    setRebuilding(true);
    setRebuildNotice(null);
    setSearchError("");
    try {
      if (mode === "semantic") {
        const res = await rebuildSearchIndex();
        const stats = res.data;
        setRebuildNotice({
          type: "success",
          message: `FAISS index rebuilt: ${stats.indexed_chunks} chunk vector(s) across ${stats.indexed_documents} document(s).`,
        });
        await loadFaissStatus();
      } else if (mode === "keyword") {
        const res = await rebuildBm25Index();
        const stats = res.data;
        setRebuildNotice({
          type: "success",
          message: `BM25 index rebuilt: ${stats.indexed_chunks} chunk(s) across ${stats.indexed_documents} document(s).`,
        });
        await loadBm25Status();
      } else {
        const [fRes, bRes] = await Promise.all([
          rebuildSearchIndex(),
          rebuildBm25Index(),
        ]);
        setRebuildNotice({
          type: "success",
          message: `Both indexes rebuilt — FAISS: ${fRes.data.indexed_chunks} vectors, BM25: ${bRes.data.indexed_chunks} chunks.`,
        });
        await Promise.all([loadFaissStatus(), loadBm25Status()]);
      }
    } catch (err) {
      setRebuildNotice({
        type: "error",
        message: err.message || "Failed to rebuild search index(es).",
      });
    } finally {
      setRebuilding(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = query.trim();

    if (!trimmed) {
      setSearchError("Please enter a search query.");
      return;
    }

    setSearching(true);
    setSearchError("");
    setHasSearchedByMode((prev) => ({ ...prev, [mode]: true }));

    try {
      const res =
        mode === "hybrid"
          ? await runHybridSearch({
              query: trimmed,
              topK,
              strategy,
              semanticWeight,
              keywordWeight: Number((1 - semanticWeight).toFixed(2)),
              documentId,
            })
          : mode === "semantic"
            ? await runSemanticSearch({
                query: trimmed,
                topK,
                documentId,
              })
            : await runKeywordSearch({
                query: trimmed,
                topK,
                documentId,
              });

      const data = res.data || {};
      setResultsByMode((prev) => ({ ...prev, [mode]: data.results || [] }));
      setMetaByMode((prev) => ({
        ...prev,
        [mode]: {
          latencyMs: data.latency_ms,
          resultCount: data.result_count ?? (data.results?.length || 0),
          strategy: data.strategy || null,
          rrfK: data.rrf_k || null,
          weights: data.weights || null,
          partialResult: Boolean(data.partial_result),
          fallbackReason: data.fallback_reason || "",
          retrievalAvailability: data.retrieval_availability || null,
          modelName: data.model_name || data.algorithm,
          processedQuery: data.processed_query || "",
        },
      }));
    } catch (err) {
      setResultsByMode((prev) => ({ ...prev, [mode]: [] }));
      setMetaByMode((prev) => ({ ...prev, [mode]: null }));
      setSearchError(err.message || `${mode} search failed.`);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Clean Header & Rebuild Action */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Search Research Papers
          </h2>
          <p className="text-xs text-slate-500">
            Search across uploaded PDFs by meaning, keywords, or both
          </p>
        </div>

        <button
          type="button"
          onClick={handleRebuildIndexes}
          disabled={rebuilding}
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border border-[#BAE6FD] bg-[#F0F9FF] px-3 py-1.5 text-xs font-semibold text-[#0284C7] transition hover:bg-[#E0F2FE] disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${rebuilding ? "animate-spin" : ""}`}
          />
          {rebuilding
            ? "Rebuilding..."
            : mode === "hybrid"
              ? "Rebuild Both Indexes"
              : mode === "semantic"
                ? "Rebuild Semantic Index"
                : "Rebuild Keyword Index"}
        </button>
      </div>

      {rebuildNotice && (
        <div
          className={`flex items-start gap-2 rounded-lg border px-4 py-2.5 text-xs font-medium ${
            rebuildNotice.type === "success"
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-rose-200 bg-rose-50 text-rose-800"
          }`}
        >
          {rebuildNotice.type === "success" ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
          ) : (
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          )}
          <span>{rebuildNotice.message}</span>
        </div>
      )}

      {/* Search & Controls Panel */}
      <Card className="space-y-5">
        <form onSubmit={handleSubmit} className="flex flex-col gap-3 sm:flex-row">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-5 w-5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search your research papers by meaning or exact keywords..."
              className="w-full rounded-xl border border-slate-200 bg-[#F8FAFC] py-3 pl-11 pr-4 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#E0F2FE]"
            />
          </div>
          <button
            type="submit"
            disabled={searching}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-[#0284C7] px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0369A1] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {searching ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Searching...
              </>
            ) : (
              <>
                <Search className="h-4 w-4" />
                Search
              </>
            )}
          </button>
        </form>

        {/* Mode toggle */}
        <div className="grid gap-3 md:grid-cols-3">
          {SEARCH_MODES.map((option) => {
            const Icon = option.icon;
            const active = mode === option.id;
            return (
              <button
                key={option.id}
                type="button"
                onClick={() => {
                  setMode(option.id);
                  setSearchError("");
                  setRebuildNotice(null);
                }}
                className={`flex items-start gap-3 rounded-xl border p-3.5 text-left transition ${
                  active
                    ? "border-[#0284C7] bg-[#E0F2FE]/60 ring-1 ring-[#0284C7]/20"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-[#F8FAFC]"
                }`}
              >
                <div
                  className={`rounded-lg p-2 ${
                    active
                      ? "bg-[#0284C7] text-white"
                      : "bg-slate-100 text-slate-500"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-slate-900">
                    {option.label}
                  </p>
                  <p className="mt-0.5 text-xs text-slate-500">{option.desc}</p>
                </div>
              </button>
            );
          })}
        </div>

        {/* Parameters row */}
        <div className="flex flex-col gap-4 border-t border-slate-100 pt-4">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <label
                htmlFor="top-k-select"
                className="text-xs font-medium text-slate-600"
              >
                Top-K
              </label>
              <select
                id="top-k-select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#E0F2FE]"
              >
                <option value={3}>Top 3</option>
                <option value={5}>Top 5</option>
                <option value={10}>Top 10</option>
                <option value={20}>Top 20</option>
              </select>
            </div>

            {mode === "hybrid" && (
              <div className="flex items-center gap-2">
                <label
                  htmlFor="strategy-select"
                  className="text-xs font-medium text-slate-600"
                >
                  Fusion
                </label>
                <select
                  id="strategy-select"
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value)}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#E0F2FE]"
                >
                  <option value="rrf">Balanced (Default)</option>
                  <option value="weighted">Custom Balance</option>
                </select>
              </div>
            )}

            <select
              value={documentId}
              onChange={(e) => setDocumentId(e.target.value)}
              className="max-w-[220px] truncate rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#E0F2FE]"
              aria-label="Filter by document"
            >
              <option value="">All Documents</option>
              {availableDocs.map((doc) => (
                <option key={doc.id} value={doc.id}>
                  {doc.filename}
                </option>
              ))}
            </select>
          </div>

          {mode === "hybrid" && strategy === "weighted" && (
            <div className="max-w-lg space-y-1.5 rounded-lg border border-slate-200/80 bg-[#F8FAFC] p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700">
                  Semantic Weight:{" "}
                  <strong className="text-[#0284C7]">
                    {Math.round(semanticWeight * 100)}%
                  </strong>
                </span>
                <span className="font-medium text-slate-700">
                  Keyword Weight:{" "}
                  <strong className="text-teal-700">
                    {Math.round((1 - semanticWeight) * 100)}%
                  </strong>
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={semanticWeight}
                onChange={(e) => setSemanticWeight(Number(e.target.value))}
                className="weight-slider w-full"
                aria-label="Semantic weight slider"
              />
              <p className="text-[11px] text-slate-500">
                Adjust the balance between meaning-based and exact keyword matching (weights sum to 100%).
              </p>
            </div>
          )}
        </div>
      </Card>

      {/* Partial result warning (explicit, never silent!) */}
      {mode === "hybrid" && activeMeta?.partialResult && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">Partial Hybrid Result</p>
            <p className="mt-0.5 leading-relaxed">
              {activeMeta.fallbackReason}
            </p>
          </div>
        </div>
      )}

      {/* Error state */}
      {searchError && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <div>
            <p className="font-semibold capitalize">{mode} Search Error</p>
            <p className="mt-0.5 leading-relaxed">{searchError}</p>
          </div>
        </div>
      )}

      {/* Results list */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            {activeHasSearched
              ? `${
                  mode === "hybrid"
                    ? "Hybrid"
                    : mode === "semantic"
                      ? "Semantic"
                      : "Keyword"
                } Results (${activeResults.length})`
              : `Ready for ${
                  mode === "hybrid"
                    ? "Hybrid Search"
                    : mode === "semantic"
                      ? "Semantic Search"
                      : "Keyword Search"
                }`}
          </h2>

          {activeMeta && (
            <span className="text-xs text-slate-500">
              {activeMeta.latencyMs} ms
            </span>
          )}
        </div>

        {searching ? (
          <Card className="flex flex-col items-center justify-center gap-2 py-12 text-slate-500">
            <Loader2 className="h-6 w-6 animate-spin text-[#0284C7]" />
            <p className="text-xs font-medium">
              Searching across your research papers...
            </p>
          </Card>
        ) : activeResults.length > 0 ? (
          <div className="space-y-3">
            {activeResults.map((result) => (
              <SearchResultCard
                key={result.chunk_id}
                result={result}
                rank={result.rank}
                searchMode={mode}
                strategy={activeMeta?.strategy || strategy}
                isLive
              />
            ))}
          </div>
        ) : activeHasSearched && !searchError ? (
          <EmptyState
            icon={Search}
            title="No matching passages found"
            description="Try a broader query, clear active document/category filters, or rebuild your search indexes."
          />
        ) : (
          <EmptyState
            icon={
              mode === "hybrid"
                ? SlidersHorizontal
                : mode === "semantic"
                  ? Sparkles
                  : Type
            }
            title="Combine meaning-based and exact keyword search"
            description="Search across all your uploaded papers to surface the most relevant passages, complete with page numbers and categories."
          />
        )}
      </div>
    </div>
  );
}
