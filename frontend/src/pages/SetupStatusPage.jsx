import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Clock,
  RefreshCw,
  Server,
  ShieldOff,
} from "lucide-react";
import { API_BASE_URL, fetchHealthStatus } from "../services/api";

function formatLabel(key) {
  return key
    .replaceAll("_", " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function StatusBadge({ status }) {
  if (status === "ready" || status === "configured") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
        <CheckCircle2 className="h-3.5 w-3.5" />
        {formatLabel(status)}
      </span>
    );
  }

  if (status === "deferred_final_phase") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 ring-1 ring-slate-200">
        <ShieldOff className="h-3.5 w-3.5" />
        Deferred
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-amber-200">
      <Clock className="h-3.5 w-3.5" />
      {formatLabel(status)}
    </span>
  );
}

export default function SetupStatusPage() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const checkBackend = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const result = await fetchHealthStatus();
      setHealth(result.data);
    } catch (err) {
      setHealth(null);
      setError(
        err.message || "Could not connect to the Flask backend server."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    checkBackend();
  }, [checkBackend]);

  return (
    <div className="min-h-screen bg-slate-50 px-4 py-10">
      <div className="mx-auto max-w-4xl space-y-6">
        <header className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-indigo-600">
                Environment &amp; Connectivity Check
              </p>
              <h1 className="mt-1 text-2xl font-bold text-slate-900">
                NLP-Based Semantic Search &amp; Document Classification
              </h1>
              <p className="mt-1 text-sm text-slate-600">
                Verifying live connection between React (Vite + Tailwind) and
                Python Flask REST API at{" "}
                <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-800">
                  {API_BASE_URL}/health
                </code>
              </p>
            </div>

            <button
              type="button"
              onClick={checkBackend}
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <RefreshCw
                className={`h-4 w-4 ${loading ? "animate-spin" : ""}`}
              />
              {loading ? "Checking..." : "Re-check Backend"}
            </button>
          </div>
        </header>

        {error && (
          <div className="flex items-start gap-3 rounded-xl bg-red-50 p-4 text-red-800 ring-1 ring-red-200">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div>
              <h2 className="text-sm font-semibold">Backend Disconnected</h2>
              <p className="mt-1 text-sm text-red-700">{error}</p>
              <p className="mt-2 text-xs text-red-600">
                Make sure Flask is running inside{" "}
                <code>backend/.venv</code> with{" "}
                <code>python run.py</code> on port 5000.
              </p>
            </div>
          </div>
        )}

        {health && (
          <>
            <section className="grid gap-4 sm:grid-cols-3">
              <div className="rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Activity className="h-4 w-4 text-emerald-600" />
                  Backend Status
                </div>
                <p className="mt-2 text-lg font-semibold capitalize text-emerald-700">
                  Connected ({health.status})
                </p>
                <p className="mt-1 text-xs text-slate-500">{health.phase}</p>
              </div>

              <div className="rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Server className="h-4 w-4 text-indigo-600" />
                  Upload &amp; Processing
                </div>
                <p className="mt-2 text-lg font-semibold text-slate-900">
                  Max {health.config.max_upload_size_mb} MB PDF
                </p>
                <p className="mt-1 text-xs capitalize text-slate-500">
                  Mode: {health.config.processing_mode}
                </p>
              </div>

              <div className="rounded-xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Clock className="h-4 w-4 text-slate-600" />
                  Planned Models
                </div>
                <p className="mt-2 truncate text-sm font-semibold text-slate-900">
                  {health.config.embedding_model}
                </p>
                <p className="mt-1 truncate text-xs text-slate-500">
                  Groq: {health.config.groq_model}
                </p>
              </div>
            </section>

            <section className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
              <h2 className="text-base font-semibold text-slate-900">
                Module &amp; Integration Readiness
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                Live readiness status reported by the Flask REST API.
              </p>

              <div className="mt-4 divide-y divide-slate-100">
                {Object.entries(health.integrations).map(([key, value]) => (
                  <div
                    key={key}
                    className="flex items-center justify-between py-3 text-sm"
                  >
                    <span className="font-medium text-slate-700">
                      {formatLabel(key)}
                    </span>
                    <StatusBadge status={value} />
                  </div>
                ))}
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
}
