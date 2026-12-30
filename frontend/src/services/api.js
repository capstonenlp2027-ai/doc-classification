const API_ORIGIN = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:5000"
).replace(/\/+$/, "");
const API_BASE_URL = `${API_ORIGIN}/api`;

export class ApiError extends Error {
  constructor(message, { status = 0, code = "API_ERROR" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export async function apiRequest(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;

  const isFormData = options.body instanceof FormData;
  const headers = isFormData
    ? { ...(options.headers || {}) }
    : {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      };

  let response;
  try {
    response = await fetch(url, {
      ...options,
      headers,
    });
  } catch {
    throw new ApiError(
      "Cannot reach the backend server. Please try again.",
      { status: 0, code: "NETWORK_ERROR" }
    );
  }

  const payload = await response.json().catch(() => null);

  if (!response.ok) {
    throw new ApiError(
      payload?.error?.message || `Request failed with status ${response.status}`,
      {
        status: response.status,
        code: payload?.error?.code || "REQUEST_FAILED",
      }
    );
  }

  return payload;
}

export function fetchHealthStatus() {
  return apiRequest("/health", { method: "GET" });
}

export { API_BASE_URL };
