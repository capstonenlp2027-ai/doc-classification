import { API_BASE_URL, ApiError, apiRequest } from "./api";

export function fetchCategories() {
  return apiRequest("/categories", { method: "GET" });
}

export function fetchDocuments({ search = "", categoryId = "", status = "" } = {}) {
  const params = new URLSearchParams();
  if (search.trim()) params.set("search", search.trim());
  if (categoryId) params.set("category_id", categoryId);
  if (status) params.set("status", status);
  const query = params.toString();
  return apiRequest(`/documents${query ? `?${query}` : ""}`, { method: "GET" });
}

export function fetchDocumentById(documentId) {
  return apiRequest(`/documents/${documentId}`, { method: "GET" });
}

export function fetchDocumentPages(documentId) {
  return apiRequest(`/documents/${documentId}/pages`, { method: "GET" });
}

export function fetchDocumentChunks(documentId) {
  return apiRequest(`/documents/${documentId}/chunks`, { method: "GET" });
}

export function reprocessDocument(documentId) {
  return apiRequest(`/documents/${documentId}/reprocess`, { method: "POST" });
}

export function generateDocumentEmbeddings(documentId) {
  return apiRequest(`/documents/${documentId}/generate-embeddings`, {
    method: "POST",
  });
}

export function classifyDocument(documentId) {
  return apiRequest(`/documents/${documentId}/classify`, {
    method: "POST",
  });
}

export function fetchEmbeddingStatus(documentId) {
  return apiRequest(`/documents/${documentId}/embedding-status`, {
    method: "GET",
  });
}

export function fetchDocumentFileUrl(documentId, { download = false } = {}) {
  const query = download ? "?download=true" : "";
  return apiRequest(`/documents/${documentId}/file-url${query}`, {
    method: "GET",
  });
}

export function deleteDocument(documentId) {
  return apiRequest(`/documents/${documentId}`, { method: "DELETE" });
}

/**
 * Upload a PDF file using XMLHttpRequest so the UI can display live progress.
 */
export function uploadDocument(file, onProgress) {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/documents/upload`);

    if (typeof onProgress === "function") {
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          onProgress(percent);
        }
      });
    }

    xhr.addEventListener("load", () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload);
      } else {
        reject(
          new ApiError(
            payload?.error?.message || `Upload failed with status ${xhr.status}`,
            {
              status: xhr.status,
              code: payload?.error?.code || "UPLOAD_FAILED",
            }
          )
        );
      }
    });

    xhr.addEventListener("error", () => {
      reject(
        new ApiError(
          "Network error while uploading. Cannot reach the backend server. Please try again.",
          { status: 0, code: "NETWORK_ERROR" }
        )
      );
    });

    xhr.send(formData);
  });
}
