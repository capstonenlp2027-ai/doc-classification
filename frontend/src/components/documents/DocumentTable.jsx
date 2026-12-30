import {
  Download,
  ExternalLink,
  Eye,
  FileText,
  Loader2,
  RotateCw,
  ScanLine,
  Sparkles,
  Tag,
  Trash2,
} from "lucide-react";
import CategoryBadge from "../common/CategoryBadge";
import StatusBadge from "../common/StatusBadge";
import EmbeddingStatusBadge from "../common/EmbeddingStatusBadge";
import { formatDate, formatFileSize } from "../../utils/formatters";

/**
 * Normalizes live document records returned by the Flask API.
 */
function normalizeRow(doc) {
  const categoryName = doc.category?.name || null;
  const categoryDescription = doc.category?.description || null;

  return {
    id: doc.id,
    filename: doc.filename,
    title: doc.title || null,
    fileSize: doc.file_size,
    uploadDate: doc.upload_date,
    status: doc.processing_status ?? "uploaded",
    categoryCode: categoryName,
    categoryDesc: categoryDescription,
    pageCount: doc.page_count ?? 0,
    chunkCount: doc.chunk_count ?? 0,
    embeddingStatus: doc.embedding_status || "not_generated",
    embeddedChunkCount: doc.embedded_chunk_count ?? 0,
    embeddingError: doc.embedding_error || null,
    isScanned: Boolean(doc.is_scanned),
    processingError: doc.processing_error || null,
    raw: doc,
  };
}

export default function DocumentTable({
  documents,
  compact = false,
  busyId = null,
  embeddingDocId = null,
  classifyingDocId = null,
  onViewDetails,
  onOpenPdf,
  onDownload,
  onReprocess,
  onGenerateEmbeddings,
  onClassifyDocument,
  onDelete,
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[820px] border-collapse text-left text-sm">
        <thead>
          <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            <th className="px-4 py-3">Document</th>
            <th className="px-4 py-3">Category</th>
            {!compact && <th className="px-4 py-3">File Size</th>}
            <th className="px-4 py-3">Upload Date</th>
            <th className="px-4 py-3">Status</th>
            {!compact && <th className="px-4 py-3">Embeddings</th>}
            {!compact && <th className="px-4 py-3 text-right">Actions</th>}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {documents.map((item) => {
            const row = normalizeRow(item);
            const isEmbedding = embeddingDocId === row.id;
            const isClassifying = classifyingDocId === row.id;
            const isBusy = busyId === row.id || isEmbedding || isClassifying;
            const canEmbed = row.status === "ready" && row.chunkCount > 0;
            const effectiveEmbedStatus = isEmbedding
              ? "processing"
              : row.embeddingStatus;

            return (
              <tr
                key={row.id}
                className="transition-colors hover:bg-slate-50/80"
              >
                <td className="px-4 py-3.5">
                  <div className="flex items-center gap-3">
                    <div
                      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                        row.isScanned
                          ? "bg-amber-50 text-amber-600"
                          : "bg-brand-50 text-brand-600"
                      }`}
                    >
                      {row.isScanned ? (
                        <ScanLine className="h-4 w-4" />
                      ) : (
                        <FileText className="h-4 w-4" />
                      )}
                    </div>
                    <div className="min-w-0">
                      <p className="max-w-[260px] truncate font-medium text-slate-900">
                        {row.filename}
                      </p>
                      <p className="text-xs text-slate-500">
                        {row.pageCount > 0 || row.chunkCount > 0
                          ? `${row.pageCount} page${row.pageCount === 1 ? "" : "s"} · ${row.chunkCount} chunk${row.chunkCount === 1 ? "" : "s"}`
                          : row.isScanned
                            ? "Scanned PDF (no selectable text)"
                            : row.status === "failed"
                              ? "Extraction failed"
                              : "Pending extraction"}
                      </p>
                    </div>
                  </div>
                </td>

                <td className="px-4 py-3.5">
                  {row.categoryCode ? (
                    <CategoryBadge
                      code={row.categoryCode}
                      name={row.categoryDesc}
                    />
                  ) : (
                    <span className="text-xs text-slate-400">Unclassified</span>
                  )}
                </td>

                {!compact && (
                  <td className="px-4 py-3.5 text-xs text-slate-600">
                    {formatFileSize(row.fileSize)}
                  </td>
                )}

                <td className="px-4 py-3.5 text-xs text-slate-600">
                  {formatDate(row.uploadDate)}
                </td>

                <td className="px-4 py-3.5" title={row.processingError || undefined}>
                  <StatusBadge status={row.status} />
                </td>

                {!compact && (
                  <td
                    className="px-4 py-3.5"
                    title={row.embeddingError || undefined}
                  >
                    <div className="flex flex-col items-start gap-1">
                      <EmbeddingStatusBadge status={effectiveEmbedStatus} />
                      <span className="text-[11px] text-slate-500">
                        {row.embeddedChunkCount} / {row.chunkCount} chunks
                      </span>
                    </div>
                  </td>
                )}

                {!compact && (
                  <td className="px-4 py-3.5">
                    <div className="flex items-center justify-end gap-1">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onViewDetails?.(row.raw)}
                        className="rounded-lg p-1.5 text-slate-500 transition hover:bg-slate-100 hover:text-slate-800 disabled:opacity-50"
                        title="Inspect metadata, pages, chunks & embeddings"
                      >
                        <Eye className="h-4 w-4" />
                      </button>
                      {onGenerateEmbeddings && (
                        <button
                          type="button"
                          disabled={isBusy || !canEmbed}
                          onClick={() => onGenerateEmbeddings(row.raw)}
                          className="rounded-lg p-1.5 text-brand-600 transition hover:bg-brand-50 hover:text-brand-700 disabled:cursor-not-allowed disabled:opacity-40"
                          title={
                            !canEmbed
                              ? "Process PDF into chunks first"
                              : row.embeddingStatus === "completed"
                                ? "Regenerate E5 embeddings"
                                : "Generate E5 embeddings"
                          }
                        >
                          {isEmbedding ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            <Sparkles className="h-4 w-4" />
                          )}
                        </button>
                      )}
                      {onClassifyDocument && (
                        <button
                          type="button"
                          disabled={isBusy || !canEmbed}
                          onClick={() => onClassifyDocument(row.raw)}
                          className="rounded-lg p-1.5 text-brand-600 transition hover:bg-brand-50 hover:text-brand-700 disabled:cursor-not-allowed disabled:opacity-40"
                          title={
                            !canEmbed
                              ? "Process PDF into chunks first"
                              : row.categoryCode
                                ? "Re-classify document"
                                : "Classify document"
                          }
                        >
                          {isClassifying ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            <Tag className="h-4 w-4" />
                          )}
                        </button>
                      )}
                      {onReprocess && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onReprocess(row.raw)}
                          className="rounded-lg p-1.5 text-slate-500 transition hover:bg-amber-50 hover:text-amber-700 disabled:opacity-50"
                          title="Reprocess PDF extraction & chunking"
                        >
                          <RotateCw
                            className={`h-4 w-4 ${busyId === row.id ? "animate-spin" : ""}`}
                          />
                        </button>
                      )}
                      {onOpenPdf && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => onOpenPdf(row.raw)}
                          className="rounded-lg p-1.5 text-slate-500 transition hover:bg-brand-50 hover:text-brand-600 disabled:opacity-50"
                          title="Open PDF (signed URL)"
                        >
                          <ExternalLink className="h-4 w-4" />
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onDownload?.(row.raw)}
                        className="rounded-lg p-1.5 text-slate-500 transition hover:bg-brand-50 hover:text-brand-600 disabled:opacity-50"
                        title="Download PDF (signed URL)"
                      >
                        <Download className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onDelete?.(row.raw)}
                        className="rounded-lg p-1.5 text-slate-500 transition hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
                        title="Delete document"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
