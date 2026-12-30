import { useRef, useState } from "react";
import { AlertCircle, FileText, Loader2, UploadCloud } from "lucide-react";
import Modal from "../common/Modal";
import { formatFileSize } from "../../utils/formatters";

const MAX_BYTES = 20 * 1024 * 1024;

export default function UploadDocumentModal({
  open,
  onClose,
  onUpload,
  uploading = false,
  progress = 0,
  serverError = "",
}) {
  const inputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [localError, setLocalError] = useState("");

  const resetAndClose = () => {
    if (uploading) return;
    setSelectedFile(null);
    setLocalError("");
    setDragActive(false);
    onClose();
  };

  const validateAndPick = (file) => {
    setLocalError("");
    if (!file) return;

    const lowerName = (file.name || "").toLowerCase();
    if (!lowerName.endsWith(".pdf")) {
      setSelectedFile(null);
      setLocalError("Only PDF files (.pdf) are allowed.");
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setLocalError("The selected PDF file is empty (0 bytes).");
      return;
    }

    if (file.size > MAX_BYTES) {
      setSelectedFile(null);
      setLocalError("File exceeds the 20 MB maximum upload limit.");
      return;
    }

    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    validateAndPick(file);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setLocalError("Please choose a PDF file before uploading.");
      return;
    }
    const ok = await onUpload(selectedFile);
    if (ok) {
      setSelectedFile(null);
      setLocalError("");
    }
  };

  const displayError = localError || serverError;

  return (
    <Modal
      open={open}
      onClose={resetAndClose}
      title="Upload Research PDF"
      subtitle="PDF only · Maximum size 20 MB · Stored privately in Supabase Storage"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        {/* Drop zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploading) setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={uploading ? undefined : handleDrop}
          onClick={() => !uploading && inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
            dragActive
              ? "border-brand-500 bg-brand-50/70"
              : "border-slate-300 bg-slate-50/70 hover:border-brand-400 hover:bg-brand-50/30"
          } ${uploading ? "cursor-not-allowed opacity-70" : ""}`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,application/pdf"
            disabled={uploading}
            className="hidden"
            onChange={(e) => validateAndPick(e.target.files?.[0])}
          />

          <div className="mb-3 rounded-xl bg-white p-3 text-brand-600 shadow-sm ring-1 ring-slate-200">
            <UploadCloud className="h-6 w-6" />
          </div>

          <p className="text-sm font-medium text-slate-800">
            Click to choose a PDF or drag and drop it here
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Files are validated by extension, size, and PDF header signature
          </p>
        </div>

        {/* Selected file preview */}
        {selectedFile && (
          <div className="flex items-center gap-3 rounded-lg border border-slate-200 bg-white px-3.5 py-2.5">
            <FileText className="h-5 w-5 shrink-0 text-brand-600" />
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-semibold text-slate-900">
                {selectedFile.name}
              </p>
              <p className="text-[11px] text-slate-500">
                {formatFileSize(selectedFile.size)}
              </p>
            </div>
          </div>
        )}

        {/* Upload progress bar */}
        {uploading && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-slate-600">
              <span className="inline-flex items-center gap-1.5 font-medium">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-brand-600" />
                {progress < 100
                  ? "Uploading PDF to backend..."
                  : "Saving to Supabase Storage & Database..."}
              </span>
              <span className="tabular-nums font-semibold">{progress}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full bg-brand-600 transition-all duration-150"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        {/* Validation / server error */}
        {displayError && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-700">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{displayError}</span>
          </div>
        )}

        <div className="flex justify-end gap-2 pt-1">
          <button
            type="button"
            disabled={uploading}
            onClick={resetAndClose}
            className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={uploading || !selectedFile}
            className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {uploading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Uploading...
              </>
            ) : (
              <>
                <UploadCloud className="h-3.5 w-3.5" />
                Upload PDF
              </>
            )}
          </button>
        </div>
      </form>
    </Modal>
  );
}
