import { AlertTriangle, Loader2 } from "lucide-react";
import Modal from "../common/Modal";

export default function DeleteConfirmModal({
  document: doc,
  onClose,
  onConfirm,
  deleting = false,
}) {
  if (!doc) return null;

  return (
    <Modal
      open={Boolean(doc)}
      onClose={deleting ? () => {} : onClose}
      title="Delete Document"
      subtitle="This action permanently removes the file from Supabase Storage and PostgreSQL."
    >
      <div className="space-y-4">
        <div className="flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <p className="leading-relaxed">
            Are you sure you want to delete{" "}
            <strong className="font-semibold">{doc.filename}</strong>? Any
            associated pages, chunks, and classification records will also be
            deleted automatically.
          </p>
        </div>

        <div className="flex justify-end gap-2">
          <button
            type="button"
            disabled={deleting}
            onClick={onClose}
            className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={deleting}
            onClick={() => onConfirm(doc)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-rose-700 disabled:opacity-50"
          >
            {deleting ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Deleting...
              </>
            ) : (
              "Delete Permanently"
            )}
          </button>
        </div>
      </div>
    </Modal>
  );
}
