import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileX,
  Loader2,
  RefreshCw,
  Search,
  UploadCloud,
  X,
} from "lucide-react";
import Card from "../components/common/Card";
import EmptyState from "../components/common/EmptyState";
import DocumentTable from "../components/documents/DocumentTable";
import DocumentDetailModal from "../components/documents/DocumentDetailModal";
import UploadDocumentModal from "../components/documents/UploadDocumentModal";
import DeleteConfirmModal from "../components/documents/DeleteConfirmModal";
import {
  classifyDocument,
  deleteDocument,
  fetchDocumentById,
  fetchDocumentFileUrl,
  fetchDocuments,
  generateDocumentEmbeddings,
  reprocessDocument,
  uploadDocument,
} from "../services/documentService";

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [supabaseUnconfigured, setSupabaseUnconfigured] = useState(false);

  // Filters
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("");

  // Modals & action states
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState("");

  const [selectedDoc, setSelectedDoc] = useState(null);
  const [docToDelete, setDocToDelete] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [busyDocId, setBusyDocId] = useState(null);
  const [embeddingDocId, setEmbeddingDocId] = useState(null);
  const [classifyingDocId, setClassifyingDocId] = useState(null);

  // Feedback banner
  const [banner, setBanner] = useState(null); // { type: 'success'|'error'|'warning', message }

  const showBanner = useCallback((type, message) => {
    setBanner({ type, message });
    if (type === "success") {
      window.setTimeout(() => {
        setBanner((current) =>
          current?.message === message ? null : current
        );
      }, 4500);
    }
  }, []);

  const loadDocuments = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchDocuments({
        search: query,
        status: statusFilter,
      });
      setDocuments(res.data?.documents || []);
      setSupabaseUnconfigured(false);
    } catch (err) {
      setDocuments([]);
      if (err.code === "SUPABASE_NOT_CONFIGURED") {
        setSupabaseUnconfigured(true);
        setBanner(null);
      } else {
        setSupabaseUnconfigured(false);
        showBanner("error", err.message || "Failed to load documents.");
      }
    } finally {
      setLoading(false);
    }
  }, [query, statusFilter, showBanner]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      loadDocuments();
    }, 200);
    return () => window.clearTimeout(timer);
  }, [loadDocuments]);

  const handleUpload = async (file) => {
    setUploading(true);
    setUploadProgress(0);
    setUploadError("");
    try {
      const res = await uploadDocument(file, setUploadProgress);
      const created = res.data?.document;
      setUploadOpen(false);

      if (created?.processing_status === "failed") {
        showBanner(
          "warning",
          `Uploaded "${created.filename}", but text extraction failed: ${
            created.processing_error || "Unsupported or scanned PDF."
          }`
        );
      } else {
        showBanner(
          "success",
          `Processed "${created?.filename || file.name}": ${
            created?.page_count || 0
          } page(s), ${created?.chunk_count || 0} chunk(s) created.`
        );
      }

      await loadDocuments();
      return true;
    } catch (err) {
      if (err.code === "SUPABASE_NOT_CONFIGURED") {
        setSupabaseUnconfigured(true);
      }
      setUploadError(err.message || "Failed to upload PDF.");
      return false;
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const handleViewDetails = async (doc) => {
    setBusyDocId(doc.id);
    try {
      const res = await fetchDocumentById(doc.id);
      setSelectedDoc(res.data?.document || doc);
    } catch (err) {
      showBanner("error", err.message || "Could not load document details.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleReprocess = async (doc) => {
    setBusyDocId(doc.id);
    try {
      const res = await reprocessDocument(doc.id);
      const updated = res.data?.document;
      if (selectedDoc?.id === doc.id && updated) {
        setSelectedDoc(updated);
      }
      if (updated?.processing_status === "failed") {
        showBanner(
          "warning",
          `Reprocessed "${doc.filename}", but extraction failed: ${
            updated.processing_error || "Unsupported or scanned PDF."
          }`
        );
      } else {
        showBanner(
          "success",
          `Reprocessed "${doc.filename}": ${updated?.page_count || 0} page(s), ${
            updated?.chunk_count || 0
          } chunk(s) refreshed.`
        );
      }
      await loadDocuments();
    } catch (err) {
      showBanner("error", err.message || "Failed to reprocess document.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleGenerateEmbeddings = async (doc) => {
    setEmbeddingDocId(doc.id);
    try {
      const res = await generateDocumentEmbeddings(doc.id);
      const payload = res.data;
      if (selectedDoc?.id === doc.id && payload?.document) {
        setSelectedDoc(payload.document);
      }
      showBanner(
        "success",
        `${
          payload?.regenerated ? "Regenerated" : "Generated"
        } ${payload?.embedded_chunk_count || 0} E5 embeddings (${
          payload?.embedding_dim || 384
        }-d) for "${doc.filename}".`
      );
      await loadDocuments();
    } catch (err) {
      showBanner("error", err.message || "Failed to generate E5 embeddings.");
      await loadDocuments();
    } finally {
      setEmbeddingDocId(null);
    }
  };

  const handleClassifyDocument = async (doc) => {
    setClassifyingDocId(doc.id);
    try {
      const res = await classifyDocument(doc.id);
      const payload = res.data;
      if (selectedDoc?.id === doc.id && payload?.document) {
        setSelectedDoc(payload.document);
      }
      const catName = payload?.category?.name || payload?.predicted_field_name || "Classified";
      const score =
        typeof payload?.decision_score === "number"
          ? ` (Decision Score: ${payload.decision_score >= 0 ? "+" : ""}${payload.decision_score.toFixed(4)})`
          : "";
      showBanner(
        "success",
        `Classified "${doc.filename}" as ${catName}${score}.`
      );
      await loadDocuments();
    } catch (err) {
      showBanner("error", err.message || "Failed to classify document.");
    } finally {
      setClassifyingDocId(null);
    }
  };

  const handleSignedFileAction = async (doc, { download = false } = {}) => {
    setBusyDocId(doc.id);
    try {
      const res = await fetchDocumentFileUrl(doc.id, { download });
      const url = res.data?.signed_url;
      if (!url) {
        throw new Error("Server did not return a signed URL.");
      }
      window.open(url, "_blank", "noopener,noreferrer");
      showBanner(
        "success",
        download
          ? `Prepared temporary download link for "${doc.filename}".`
          : `Opened "${doc.filename}" via short-lived signed URL.`
      );
    } catch (err) {
      showBanner("error", err.message || "Could not generate signed file URL.");
    } finally {
      setBusyDocId(null);
    }
  };

  const handleConfirmDelete = async (doc) => {
    setDeleting(true);
    try {
      await deleteDocument(doc.id);
      setDocToDelete(null);
      if (selectedDoc?.id === doc.id) setSelectedDoc(null);
      showBanner(
        "success",
        `Deleted "${doc.filename}" from Storage and database.`
      );
      await loadDocuments();
    } catch (err) {
      showBanner("error", err.message || "Failed to delete document.");
    } finally {
      setDeleting(false);
    }
  };

  const clearFilters = () => {
    setQuery("");
    setStatusFilter("");
  };

  const hasFilters = Boolean(query.trim() || statusFilter);

  return (
    <div className="space-y-6">
      {/* Feedback Banner */}
      {banner && (
        <div
          className={`flex items-start justify-between gap-3 rounded-lg border px-4 py-3 text-xs font-medium ${
            banner.type === "success"
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : banner.type === "warning"
                ? "border-amber-200 bg-amber-50 text-amber-900"
                : "border-rose-200 bg-rose-50 text-rose-800"
          }`}
        >
          <div className="flex items-start gap-2">
            {banner.type === "success" ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : (
              <AlertCircle
                className={`mt-0.5 h-4 w-4 shrink-0 ${
                  banner.type === "warning"
                    ? "text-amber-600"
                    : "text-rose-600"
                }`}
              />
            )}
            <span>{banner.message}</span>
          </div>
          <button
            type="button"
            onClick={() => setBanner(null)}
            className="rounded p-0.5 opacity-70 hover:opacity-100"
            aria-label="Dismiss notification"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Supabase Not Configured Notice */}
      {supabaseUnconfigured && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/90 p-5 text-xs text-amber-900">
          <h2 className="text-sm font-semibold">
            Supabase credentials needed in <code>backend/.env</code>
          </h2>
          <p className="mt-1.5 leading-relaxed text-amber-800">
            The Flask document &amp; processing APIs are ready, but{" "}
            <code>SUPABASE_URL</code> and{" "}
            <code>SUPABASE_SERVICE_ROLE_KEY</code> are not set yet. Run both{" "}
            <code>001_initial_schema.sql</code>,{" "}
            <code>002_phase3_processing_metadata.sql</code>, and{" "}
            <code>003_phase4_e5_embeddings.sql</code>, create the private{" "}
            <code>documents</code> bucket, add credentials to{" "}
            <code>backend/.env</code>, and restart Flask.
          </p>
        </div>
      )}

      {/* Toolbar */}
      <Card padding="p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-1 flex-col gap-3 sm:flex-row">
            <div className="relative flex-1 sm:max-w-xs">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search by filename..."
                className="input-field pl-9"
              />
            </div>

            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="input-field sm:w-40"
              aria-label="Filter by status"
            >
              <option value="">All Statuses</option>
              <option value="uploaded">Uploaded</option>
              <option value="processing">Processing</option>
              <option value="ready">Indexed</option>
              <option value="failed">Failed</option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => {
              setUploadError("");
              setUploadOpen(true);
            }}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0284C7] px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#0369A1]"
          >
            <UploadCloud className="h-4 w-4" />
            Upload PDF (Max 20 MB)
          </button>
        </div>
      </Card>

      {/* Document table / states */}
      {loading ? (
        <Card className="flex flex-col items-center justify-center gap-2 py-14 text-slate-500">
          <Loader2 className="h-6 w-6 animate-spin text-brand-600" />
          <p className="text-xs font-medium">Loading documents from Flask API...</p>
        </Card>
      ) : documents.length > 0 ? (
        <Card padding="p-0" className="overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3">
            <p className="text-xs font-medium text-slate-600">
              Showing{" "}
              <span className="font-semibold text-slate-900">
                {documents.length}
              </span>{" "}
              document{documents.length === 1 ? "" : "s"}
            </p>
            <span className="text-[11px] text-slate-400">
              Click the eye icon to inspect pages &amp; chunks
            </span>
          </div>
          <DocumentTable
            documents={documents}
            busyId={busyDocId}
            embeddingDocId={embeddingDocId}
            classifyingDocId={classifyingDocId}
            onViewDetails={handleViewDetails}
            onReprocess={handleReprocess}
            onGenerateEmbeddings={handleGenerateEmbeddings}
            onClassifyDocument={handleClassifyDocument}
            onOpenPdf={(doc) => handleSignedFileAction(doc, { download: false })}
            onDownload={(doc) => handleSignedFileAction(doc, { download: true })}
            onDelete={(doc) => setDocToDelete(doc)}
          />
        </Card>
      ) : (
        <EmptyState
          icon={FileX}
          title={
            supabaseUnconfigured
              ? "Waiting for Supabase setup"
              : hasFilters
                ? "No matching documents found"
                : "No documents uploaded yet"
          }
          description={
            supabaseUnconfigured
              ? "Once Supabase credentials are added to backend/.env, uploaded PDFs will be extracted and chunked automatically."
              : hasFilters
                ? "Try clearing your filename search or status filter."
                : "Upload your first PDF (up to 20 MB) to extract pages, preprocess text with NLTK, and inspect chunks."
          }
          action={
            hasFilters ? (
              <button
                type="button"
                onClick={clearFilters}
                className="rounded-lg bg-navy-800 px-4 py-2 text-xs font-medium text-white transition hover:bg-navy-700"
              >
                Clear Filters
              </button>
            ) : !supabaseUnconfigured ? (
              <button
                type="button"
                onClick={() => {
                  setUploadError("");
                  setUploadOpen(true);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-brand-700"
              >
                <UploadCloud className="h-4 w-4" />
                Upload First PDF
              </button>
            ) : null
          }
        />
      )}

      <UploadDocumentModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUpload={handleUpload}
        uploading={uploading}
        progress={uploadProgress}
        serverError={uploadError}
      />

      <DocumentDetailModal
        document={selectedDoc}
        onClose={() => setSelectedDoc(null)}
        busy={busyDocId === selectedDoc?.id}
        embeddingBusy={embeddingDocId === selectedDoc?.id}
        onReprocess={handleReprocess}
        onGenerateEmbeddings={handleGenerateEmbeddings}
        onOpenPdf={(doc) => handleSignedFileAction(doc, { download: false })}
        onDownload={(doc) => handleSignedFileAction(doc, { download: true })}
      />

      <DeleteConfirmModal
        document={docToDelete}
        onClose={() => setDocToDelete(null)}
        onConfirm={handleConfirmDelete}
        deleting={deleting}
      />
    </div>
  );
}
