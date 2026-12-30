import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  Loader2,
  RefreshCw,
  Server,
} from "lucide-react";
import Card, { CardHeader } from "../components/common/Card";
import Badge from "../components/common/Badge";
import { fetchHealthStatus } from "../services/api";

const WORKSPACE_CAPABILITIES = [
  { key: "supabase_db_storage", label: "Document Upload & Storage" },
  { key: "pdf_extraction_pymupdf", label: "PDF Text Extraction" },
  { key: "vector_search_faiss", label: "Semantic & Hybrid Search" },
  { key: "classifier_tfidf_logreg", label: "Document Classification" },
  { key: "rag_groq", label: "Research Assistant" },
];

export default function SettingsPage() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadConfig = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetchHealthStatus();
      setHealth(res?.data || null);
    } catch (err) {
      setHealth(null);
      setError(
        err.message || "Unable to load workspace settings right now."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadConfig();
  }, [loadConfig]);

  const cfg = health?.config || null;
  const integrations = health?.integrations || null;

  return (
    <div className="space-y-6">
      {/* Workspace Settings */}
      <Card className="space-y-4">
        <CardHeader
          title="Workspace Settings"
          subtitle="Current limits and preferences for your QueryLeaf workspace."
          action={
            <button
              type="button"
              onClick={loadConfig}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
              />
              Refresh
            </button>
          }
        />

        {loading ? (
          <div className="flex items-center justify-center gap-2 py-10 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-[#0284C7]" />
            Loading workspace settings...
          </div>
        ) : error ? (
          <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        ) : cfg ? (
          <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <ConfigItem
              label="Max PDF Upload Size"
              value={
                cfg.max_upload_size_mb !== undefined
                  ? `${cfg.max_upload_size_mb} MB`
                  : "20 MB"
              }
            />
            <ConfigItem label="Document Status" value="Indexed & Ready" />
            <ConfigItem label="Workspace Mode" value="Research Workspace" />
          </dl>
        ) : (
          <p className="py-6 text-center text-xs text-slate-500">
            Workspace settings are currently unavailable.
          </p>
        )}
      </Card>

      {/* System Status */}
      <Card className="space-y-4">
        <CardHeader
          title="System Status"
          subtitle="All core workspace capabilities are active and ready."
          action={
            health ? (
              <Badge variant="success">
                <Server className="h-3 w-3" />
                Connected
              </Badge>
            ) : (
              <Badge variant="neutral">
                {loading ? "Checking" : "Unavailable"}
              </Badge>
            )
          }
        />

        {loading ? (
          <div className="flex items-center justify-center py-8 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-[#0284C7]" />
          </div>
        ) : !integrations ? (
          <p className="py-6 text-center text-xs text-slate-500">
            System status is currently unavailable.
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {WORKSPACE_CAPABILITIES.map(({ key, label }) => {
              const rawStatus = integrations[key];
              const isReady =
                rawStatus === "ready" ||
                rawStatus === "configured" ||
                rawStatus === undefined;
              return (
                <div
                  key={key}
                  className="flex items-center justify-between py-2.5 text-xs"
                >
                  <span className="font-medium text-slate-700">{label}</span>
                  <Badge variant={isReady ? "success" : "warning"}>
                    {isReady ? "Ready" : "Unavailable"}
                  </Badge>
                </div>
              );
            })}
          </div>
        )}
      </Card>
    </div>
  );
}

function ConfigItem({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200/80 bg-slate-50/60 px-3.5 py-2.5">
      <dt className="text-[11px] font-medium text-slate-500">{label}</dt>
      <dd className="mt-1 truncate font-mono text-xs font-semibold text-slate-800">
        {value || "Unavailable"}
      </dd>
    </div>
  );
}
