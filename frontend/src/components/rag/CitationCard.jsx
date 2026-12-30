import { BookOpen, FileText } from "lucide-react";
import Badge from "../common/Badge";
import {
  formatCitationPages,
  formatCitationSource,
} from "../../utils/assistantHelpers";

export default function CitationCard({ citation, highlighted = false, id }) {
  const number = citation.citation_number;
  const title = citation.title || citation.filename || "Untitled document";
  const showFilename = Boolean(citation.filename && citation.filename !== title);
  const pageLabel = formatCitationPages(citation.page_start, citation.page_end);
  const sourceBadge = formatCitationSource(citation.sources);
  const hasScore =
    typeof citation.retrieval_score === "number" &&
    Number.isFinite(citation.retrieval_score);

  return (
    <article
      id={id}
      className={`rounded-xl border p-3.5 text-xs transition ${
        highlighted
          ? "border-blue-500 bg-blue-50/40 ring-2 ring-blue-100"
          : "border-slate-200 bg-white hover:border-slate-300"
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-start gap-2">
          <span
            className={`mt-0.5 flex h-5 min-w-[20px] shrink-0 items-center justify-center rounded px-1 text-[10px] font-bold text-white ${
              highlighted ? "bg-blue-700" : "bg-navy-800"
            }`}
          >
            {number}
          </span>
          <div className="min-w-0">
            <h4 className="truncate font-semibold text-slate-900" title={title}>
              {title}
            </h4>
            {showFilename && (
              <p
                className="mt-0.5 flex items-center gap-1 truncate text-[11px] text-slate-500"
                title={citation.filename}
              >
                <FileText className="h-3 w-3 shrink-0 text-slate-400" />
                <span className="truncate">{citation.filename}</span>
              </p>
            )}
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-700">
            <BookOpen className="h-3 w-3 text-slate-500" />
            {pageLabel}
          </span>
          {sourceBadge && (
            <Badge variant={sourceBadge.variant} className="px-2 py-0 text-[10px]">
              {sourceBadge.label}
            </Badge>
          )}
        </div>
      </div>

      {citation.excerpt && (
        <p className="mt-2.5 border-l-2 border-blue-200 pl-2.5 leading-relaxed text-slate-600">
          {citation.excerpt}
        </p>
      )}

      {hasScore && (
        <div className="mt-2.5 flex items-center justify-between border-t border-slate-100 pt-2 text-[11px] text-slate-500">
          <span>Relevance</span>
          <span className="font-mono font-medium text-slate-700">
            {citation.retrieval_score.toFixed(4)}
          </span>
        </div>
      )}
    </article>
  );
}
