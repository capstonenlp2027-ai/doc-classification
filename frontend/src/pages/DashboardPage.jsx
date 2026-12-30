import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowRight,
  BookOpen,
  FileText,
  Layers,
  Loader2,
  RefreshCw,
  Search,
} from "lucide-react";
import Card, { CardHeader } from "../components/common/Card";
import StatCard from "../components/common/StatCard";
import Badge from "../components/common/Badge";
import EmptyState from "../components/common/EmptyState";
import CategoryDistributionChart from "../components/classification/CategoryDistributionChart";
import DocumentTable from "../components/documents/DocumentTable";
import { fetchDocuments } from "../services/documentService";

export default function DashboardPage() {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetchDocuments();
      setDocuments(res?.data?.documents || []);
    } catch (err) {
      setDocuments([]);
      setError(
        err.message || "Unable to load document statistics from the backend."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const hasData = !loading && !error;
  const totalDocs = hasData ? documents.length : "—";
  const totalPages = hasData
    ? documents.reduce((sum, d) => sum + (d.page_count || 0), 0)
    : "—";
  const totalChunks = hasData
    ? documents.reduce((sum, d) => sum + (d.chunk_count || 0), 0)
    : "—";
  const recentDocs = documents.slice(0, 5);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Workspace Overview
          </h2>
          <p className="text-xs text-slate-500">
            Summary of uploaded papers, processed pages, and document categories
          </p>
        </div>
        <button
          type="button"
          onClick={loadDashboard}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <div>
            <p className="font-semibold">Failed to load dashboard data</p>
            <p className="mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {/* KPI cards */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Documents"
          value={totalDocs}
          sublabel={
            loading
              ? "Loading from database..."
              : error
                ? "Data unavailable"
                : "PDFs stored in Supabase"
          }
          icon={FileText}
          badge={
            hasData ? (
              <Badge variant="success">Live</Badge>
            ) : (
              <Badge variant="neutral">{loading ? "Loading" : "Unavailable"}</Badge>
            )
          }
        />
        <StatCard
          label="Processed Pages"
          value={totalPages}
          sublabel={
            loading
              ? "Loading from database..."
              : error
                ? "Data unavailable"
                : "Total extracted PDF pages"
          }
          icon={BookOpen}
          accent="bg-slate-100 text-navy-700"
          badge={
            hasData ? (
              <Badge variant="success">Live</Badge>
            ) : (
              <Badge variant="neutral">{loading ? "Loading" : "Unavailable"}</Badge>
            )
          }
        />
        <StatCard
          label="Document Chunks"
          value={totalChunks}
          sublabel={
            loading
              ? "Loading from database..."
              : error
                ? "Data unavailable"
                : "Total indexed text chunks"
          }
          icon={Layers}
          accent="bg-indigo-50 text-indigo-600"
          badge={
            hasData ? (
              <Badge variant="success">Live</Badge>
            ) : (
              <Badge variant="neutral">{loading ? "Loading" : "Unavailable"}</Badge>
            )
          }
        />
        <StatCard
          label="Total Searches"
          value="—"
          sublabel="Search log API not implemented"
          icon={Search}
          accent="bg-emerald-50 text-emerald-600"
          badge={<Badge variant="neutral">Unavailable</Badge>}
        />
      </section>

      {/* Main grid: Category chart + Recent activity */}
      <section className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader
            title="Document Category Distribution"
            subtitle="Assigned categories across uploaded documents"
            action={
              hasData ? (
                <Badge variant="success">Live Data</Badge>
              ) : (
                <Badge variant="neutral">{loading ? "Loading" : "Unavailable"}</Badge>
              )
            }
          />
          <div className="mt-5">
            {loading ? (
              <div className="flex h-64 items-center justify-center text-slate-400">
                <Loader2 className="h-5 w-5 animate-spin text-brand-600" />
              </div>
            ) : error ? (
              <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-4 text-center text-xs text-slate-500">
                Category distribution is unavailable right now.
              </div>
            ) : (
              <CategoryDistributionChart
                documents={documents}
                variant="doughnut"
                heightClass="h-64"
              />
            )}
          </div>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader
            title="Recent Activity"
            subtitle="Workspace event history"
          />
          <div className="mt-4 flex h-56 items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-4 text-center">
            <div>
              <p className="text-xs font-semibold text-slate-700">
                No recent activity.
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                No activity-log API endpoint is currently configured in the backend.
              </p>
            </div>
          </div>
        </Card>
      </section>

      {/* Recent uploads table */}
      <Card padding="p-0" className="overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Recent Uploads
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Latest uploaded documents from Supabase
            </p>
          </div>
          <Link
            to="/documents"
            className="inline-flex items-center gap-1 text-xs font-medium text-brand-600 transition hover:text-brand-700"
          >
            View all
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {loading ? (
          <div className="flex items-center justify-center gap-2 py-12 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-brand-600" />
            Loading recent documents...
          </div>
        ) : error ? (
          <div className="py-10 text-center text-xs text-slate-500">
            Unable to load uploaded documents.
          </div>
        ) : recentDocs.length === 0 ? (
          <div className="p-6">
            <EmptyState
              icon={FileText}
              title="No documents uploaded yet."
              description="Upload a research PDF in My Documents to populate dashboard metrics and search indexes."
              action={
                <Link
                  to="/documents"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-brand-700"
                >
                  Go to My Documents
                </Link>
              }
            />
          </div>
        ) : (
          <DocumentTable documents={recentDocs} compact />
        )}
      </Card>
    </div>
  );
}
