import { BookOpen, FileText } from "lucide-react";
import Card from "../common/Card";
import CategoryBadge from "../common/CategoryBadge";
import { formatScore } from "../../utils/formatters";

const SOURCE_BADGE = {
  both: {
    label: "Semantic + Keyword",
    className: "bg-indigo-50 text-indigo-700 ring-indigo-200/80",
  },
  semantic: {
    label: "Semantic Only",
    className: "bg-brand-50 text-brand-700 ring-brand-200/80",
  },
  keyword: {
    label: "Keyword Only",
    className: "bg-emerald-50 text-emerald-700 ring-emerald-200/80",
  },
};

export default function SearchResultCard({
  result,
  rank,
  searchMode,
  isLive = false,
  strategy = "rrf",
}) {
  const pageStart = result.page_start ?? result.pageStart ?? 1;
  const pageEnd = result.page_end ?? result.pageEnd ?? pageStart;
  const pageLabel =
    pageStart === pageEnd ? `Page ${pageStart}` : `Pages ${pageStart}–${pageEnd}`;

  const title = result.document_title || result.filename;
  const filename = result.filename;
  const snippet = result.content ?? result.snippet ?? "";
  const isKeywordLive = isLive && searchMode === "keyword";
  const isHybridLive = isLive && searchMode === "hybrid";

  const displayScore = isHybridLive
    ? result.hybrid_score
    : result.similarity_score ?? result.bm25_score ?? result.displayScore;

  const categoryCode = result.category?.name ?? result.categoryCode ?? null;
  const categoryName = result.category?.description ?? categoryCode ?? null;

  const matchedTerms = result.matched_terms ?? result.keywords ?? [];
  const sourceBadge =
    isHybridLive && result.sources ? SOURCE_BADGE[result.sources] : null;

  return (
    <Card hover className="space-y-3">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex items-start gap-3">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-navy-800 text-xs font-semibold text-white">
            #{rank}
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <FileText className="h-4 w-4 shrink-0 text-brand-600" />
              <h3 className="truncate text-sm font-semibold text-slate-900">
                {title}
              </h3>
              {sourceBadge && (
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ring-inset ${sourceBadge.className}`}
                >
                  {sourceBadge.label}
                </span>
              )}
            </div>
            {title !== filename && (
              <p className="mt-0.5 truncate text-[11px] text-slate-500">
                {filename}
              </p>
            )}
            <div className="mt-1.5 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
                <BookOpen className="h-3 w-3" />
                {pageLabel}
              </span>
              {result.chunk_index !== undefined && (
                <span className="rounded-md bg-slate-50 px-2 py-0.5 text-[11px] text-slate-500 ring-1 ring-slate-200/80">
                  Chunk #{result.chunk_index}
                </span>
              )}
              {categoryCode && (
                <CategoryBadge code={categoryCode} name={categoryName} />
              )}
            </div>
          </div>
        </div>

        {/* Score pill */}
        <div className="flex shrink-0 flex-col items-start rounded-lg border border-[#BAE6FD] bg-[#F0F9FF]/80 px-3 py-1.5 sm:items-end">
          <span className="text-[10px] font-medium uppercase tracking-wide text-[#0369A1]">
            Match Score
          </span>
          <span className="text-base font-bold text-[#0284C7]">
            {isHybridLive && strategy === "rrf"
              ? Number(displayScore).toFixed(4)
              : formatScore(displayScore)}
          </span>
        </div>
      </div>

      <p className="rounded-lg bg-slate-50 px-3.5 py-2.5 text-sm leading-relaxed text-slate-700">
        {snippet}
      </p>

      {/* Footer metadata */}
      {isHybridLive ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
          <div className="flex flex-wrap items-center gap-3">
            <span>
              Semantic:{" "}
              <strong className="text-slate-700">
                {result.semantic_rank ? `#${result.semantic_rank}` : "—"}
              </strong>
              {result.semantic_score !== null &&
                result.semantic_score !== undefined &&
                ` (${formatScore(result.semantic_score)})`}
            </span>
            <span>
              Keyword:{" "}
              <strong className="text-slate-700">
                {result.keyword_rank ? `#${result.keyword_rank}` : "—"}
              </strong>
              {result.bm25_score !== null &&
                result.bm25_score !== undefined &&
                ` (${formatScore(result.bm25_score)})`}
            </span>
          </div>

          {matchedTerms.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              {matchedTerms.slice(0, 5).map((term) => (
                <span
                  key={term}
                  className="rounded bg-brand-50 px-1.5 py-0.5 font-mono text-[10px] text-brand-700 ring-1 ring-brand-100"
                >
                  {term}
                </span>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
          <div className="flex flex-wrap items-center gap-2">
            {isKeywordLive && matchedTerms.length > 0 && (
              <>
                <span className="font-medium text-slate-400">Matched tokens:</span>
                {matchedTerms.map((term) => (
                  <span
                    key={term}
                    className="rounded bg-brand-50 px-1.5 py-0.5 font-mono text-[10px] text-brand-700 ring-1 ring-brand-100"
                  >
                    {term}
                  </span>
                ))}
              </>
            )}
            {!isKeywordLive && result.author && (
              <span>Author: {result.author}</span>
            )}
            {result.word_count > 0 && <span>{result.word_count} words</span>}
          </div>
        </div>
      )}
    </Card>
  );
}
