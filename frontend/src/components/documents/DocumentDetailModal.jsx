import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Download,
  ExternalLink,
  Layers,
  Loader2,
  RotateCw,
  ScanLine,
  Sparkles,
  X,
} from "lucide-react";
import CategoryBadge from "../common/CategoryBadge";
import StatusBadge from "../common/StatusBadge";
import EmbeddingStatusBadge from "../common/EmbeddingStatusBadge";
import {
  fetchDocumentChunks,
  fetchDocumentPages,
} from "../../services/documentService";
import { formatDate, formatFileSize } from "../../utils/formatters";

export default function DocumentDetailModal({
  document: doc,
  onClose,
  onOpenPdf,
  onDownload,
  onReprocess,
  onGenerateEmbeddings,
  embeddingBusy = false,
  busy = false,
}) {
  const [activeTab, setActiveTab] = useState("overview");
  const [pages, setPages] = useState([]);
  const [chunks, setChunks] = useState([]);
  const [loadingTab, setLoadingTab] = useState(false);
  const [tabError, setTabError] = useState("");
  const [loadedDocId, setLoadedDocId] = useState(null);

  useEffect(() => {
    if (!doc) return;
    setActiveTab("overview");
    setPages([]);
    setChunks([]);
    setTabError("");
    setLoadedDocId(null);
  }, [doc?.id]);

  useEffect(() => {
    if (!doc) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [doc, onClose]);

  useEffect(() => {
    if (!doc || activeTab === "overview") return;
    if (loadedDocId === `${doc.id}:${activeTab}`) return;

    let cancelled = false;
    const load = async () => {
      setLoadingTab(true);
      setTabError("");
      try {
        if (activeTab === "pages") {
          const res = await fetchDocumentPages(doc.id);
          if (!cancelled) setPages(res.data?.pages || []);
        } else if (activeTab === "chunks") {
          const res = await fetchDocumentChunks(doc.id);
          if (!cancelled) setChunks(res.data?.chunks || []);
        }
        if (!cancelled) setLoadedDocId(`${doc.id}:${activeTab}`);
      } catch (err) {
        if (!cancelled) {
          setTabError(err.message || "Failed to load extracted content.");
        }
      } finally {
        if (!cancelled) setLoadingTab(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [doc, activeTab, loadedDocId]);

  if (!doc) return null;

  const fileSize = doc.file_size ?? doc.fileSizeBytes;
  const uploadDate = doc.upload_date ?? doc.uploadDate;
  const status = doc.processing_status ?? doc.status ?? "uploaded";
  const categoryCode = doc.category?.name ?? doc.categoryCode ?? null;
  const categoryDesc = doc.category?.description ?? doc.categoryName ?? null;
  const pageCount = doc.page_count ?? 0;
  const chunkCount = doc.chunk_count ?? 0;
  const wordCount = doc.word_count ?? 0;
  const embeddingStatus = embeddingBusy
    ? "processing"
    : doc.embedding_status || "not_generated";
  const embeddedChunkCount = doc.embedded_chunk_count ?? 0;
  const canEmbed = status === "ready" && chunkCount > 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-navy-900/45 p-4 backdrop-blur-[1px]"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-6 py-4">
          <div className="min-w-0">
            <h3 className="truncate text-base font-semibold text-slate-900">
              {doc.title || doc.filename}
            </h3>
            <p className="mt-0.5 truncate text-xs text-slate-500">
              {doc.filename}
              {doc.author ? ` · Author: ${doc.author}` : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 border-b border-slate-200 bg-[#F8FAFC] px-6 pt-2">
          {[
            { id: "overview", label: "Overview" },
            { id: "pages", label: `Extracted Pages (${pageCount})` },
            { id: "chunks", label: `Text Chunks (${chunkCount})` },
          ].map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`border-b-2 px-3.5 py-2 text-xs font-semibold transition ${
                  active
                    ? "border-[#0284C7] text-[#0284C7]"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-6 py-5">
          {activeTab === "overview" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                {categoryDesc || categoryCode ? (
                  <CategoryBadge
                    code={categoryDesc || categoryCode}
                    name={categoryDesc || categoryCode}
                  />
                ) : (
                  <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs text-slate-500">
                    Unclassified
                  </span>
                )}
                <StatusBadge status={status} />
                {doc.is_scanned && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
                    <ScanLine className="h-3 w-3" />
                    Scanned / No Text Layer
                  </span>
                )}
              </div>

              {doc.processing_error && (
                <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <div>
                    <p className="font-semibold">Processing Notice</p>
                    <p className="mt-0.5 leading-relaxed">
                      {doc.processing_error}
                    </p>
                  </div>
                </div>
              )}

              <dl className="grid grid-cols-2 gap-3 rounded-xl bg-[#F8FAFC] p-4 text-xs sm:grid-cols-5">
                <div>
                  <dt className="text-slate-500">Pages</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                    {pageCount}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Chunks</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                    {chunkCount}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Word Count</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                    {wordCount.toLocaleString()}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">File Size</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                    {formatFileSize(fileSize)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Uploaded</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900">
                    {formatDate(uploadDate)}
                  </dd>
                </div>
              </dl>

              {/* Search Indexing Status Card */}
              <div className="rounded-xl border border-[#BAE6FD] bg-[#F0F9FF]/70 p-4">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                        <Sparkles className="h-3.5 w-3.5 text-[#0284C7]" />
                        Search Indexing
                      </span>
                      <EmbeddingStatusBadge status={embeddingStatus} />
                    </div>
                    <p className="text-[11px] text-slate-600">
                      <strong>
                        {embeddedChunkCount} / {chunkCount}
                      </strong>{" "}
                      passages indexed and ready for search
                    </p>
                  </div>

                  {onGenerateEmbeddings && (
                    <button
                      type="button"
                      disabled={embeddingBusy || busy || !canEmbed}
                      onClick={() => onGenerateEmbeddings(doc)}
                      className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-[#0284C7] px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#0369A1] disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {embeddingBusy ? (
                        <>
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          Indexing...
                        </>
                      ) : doc.embedding_status === "completed" ? (
                        <>
                          <RotateCw className="h-3.5 w-3.5" />
                          Re-index
                        </>
                      ) : (
                        <>
                          <Sparkles className="h-3.5 w-3.5" />
                          Index Passages
                        </>
                      )}
                    </button>
                  )}
                </div>

                {doc.embedding_error && (
                  <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{doc.embedding_error}</span>
                  </div>
                )}

                {!canEmbed && (
                  <p className="mt-2 text-[11px] text-slate-500">
                    Extract text into chunks before indexing for search.
                  </p>
                )}
              </div>
            </div>
          )}

          {activeTab === "pages" && (
            <div className="space-y-3">
              {loadingTab ? (
                <div className="flex items-center justify-center gap-2 py-12 text-xs text-slate-500">
                  <Loader2 className="h-4 w-4 animate-spin text-[#0284C7]" />
                  Loading extracted pages...
                </div>
              ) : tabError ? (
                <p className="rounded-lg bg-rose-50 p-3 text-xs text-rose-700">
                  {tabError}
                </p>
              ) : pages.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-xs text-slate-500">
                  No extracted pages stored for this document yet. Try clicking{" "}
                  <strong>Reprocess</strong> if it is a text-based PDF.
                </p>
              ) : (
                pages.map((page) => (
                  <div
                    key={page.id}
                    className="rounded-xl border border-slate-200 bg-white p-4"
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 rounded-md bg-[#E0F2FE] px-2.5 py-0.5 text-[11px] font-semibold text-[#0284C7]">
                        <BookOpen className="h-3 w-3" />
                        Page {page.page_number}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {page.word_count || 0} words
                      </span>
                    </div>

                    {page.extraction_warning && (
                      <div className="mb-2 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-800">
                        {page.extraction_warning}
                      </div>
                    )}

                    <pre className="max-h-56 overflow-y-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 font-sans text-xs leading-relaxed text-slate-700">
                      {page.extracted_text || "(No selectable text on this page)"}
                    </pre>
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "chunks" && (
            <div className="space-y-4">
              <p className="rounded-lg border border-[#BAE6FD] bg-[#F0F9FF] px-3.5 py-2 text-[11px] text-slate-700">
                <strong>Dual representation:</strong> Original readable passages
                power meaning-based search and answers, while cleaned text
                powers exact keyword matching.
              </p>

              {loadingTab ? (
                <div className="flex items-center justify-center gap-2 py-12 text-xs text-slate-500">
                  <Loader2 className="h-4 w-4 animate-spin text-[#0284C7]" />
                  Loading document chunks...
                </div>
              ) : tabError ? (
                <p className="rounded-lg bg-rose-50 p-3 text-xs text-rose-700">
                  {tabError}
                </p>
              ) : chunks.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-xs text-slate-500">
                  No chunks generated for this document yet.
                </p>
              ) : (
                chunks.map((chunk) => {
                  const pageLabel =
                    chunk.page_start === chunk.page_end
                      ? `Page ${chunk.page_start}`
                      : `Pages ${chunk.page_start}–${chunk.page_end}`;

                  return (
                    <div
                      key={chunk.id}
                      className="rounded-xl border border-slate-200 bg-white p-4"
                    >
                      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="inline-flex items-center gap-1 rounded-md bg-[#0284C7] px-2 py-0.5 text-[11px] font-semibold text-white">
                            <Layers className="h-3 w-3" />
                            Chunk #{chunk.chunk_index}
                          </span>
                          <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                            {pageLabel}
                          </span>
                          {chunk.embedded_at ? (
                            <span className="rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-emerald-200/80">
                              Indexed
                            </span>
                          ) : (
                            <span className="rounded-md bg-slate-50 px-2 py-0.5 text-[11px] text-slate-400 ring-1 ring-slate-200/80">
                              Not indexed
                            </span>
                          )}
                        </div>
                        <span className="text-[11px] text-slate-500">
                          {chunk.word_count || 0} words
                        </span>
                      </div>

                      <div className="grid gap-3 md:grid-cols-2">
                        <div>
                          <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                            Original Passage
                          </p>
                          <div className="max-h-48 overflow-y-auto rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 text-xs leading-relaxed text-slate-700">
                            {chunk.content}
                          </div>
                        </div>

                        <div>
                          <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-[#0284C7]">
                            Cleaned Text
                          </p>
                          <div className="max-h-48 overflow-y-auto rounded-lg border border-[#BAE6FD]/70 bg-[#F0F9FF]/50 p-3 font-mono text-[11px] leading-relaxed text-slate-700">
                            {chunk.processed_text || "(empty)"}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </div>

        {/* Footer actions */}
        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-100 bg-slate-50/60 px-6 py-3">
          {onReprocess && (
            <button
              type="button"
              disabled={busy}
              onClick={() => onReprocess(doc)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-800 transition hover:bg-amber-100 disabled:opacity-50"
            >
              <RotateCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
              Reprocess
            </button>
          )}
          {onOpenPdf && (
            <button
              type="button"
              disabled={busy}
              onClick={() => onOpenPdf(doc)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#BAE6FD] bg-[#F0F9FF] px-3.5 py-2 text-xs font-semibold text-[#0284C7] transition hover:bg-[#E0F2FE] disabled:opacity-50"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              View PDF
            </button>
          )}
          {onDownload && (
            <button
              type="button"
              disabled={busy}
              onClick={() => onDownload(doc)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0284C7] px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-[#0369A1] disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" />
              Download
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
