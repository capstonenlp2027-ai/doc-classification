import { Layers, Loader2 } from "lucide-react";
import Card, { CardHeader } from "../common/Card";
import Badge from "../common/Badge";

const DOMAIN_ACCENTS = {
  "1": {
    border: "border-emerald-200/80",
    headerBg: "bg-emerald-50/60",
    dot: "bg-emerald-600",
    text: "text-emerald-900",
  },
  "2": {
    border: "border-amber-200/80",
    headerBg: "bg-amber-50/60",
    dot: "bg-amber-600",
    text: "text-amber-900",
  },
  "3": {
    border: "border-blue-200/80",
    headerBg: "bg-blue-50/60",
    dot: "bg-blue-600",
    text: "text-blue-900",
  },
  "4": {
    border: "border-rose-200/80",
    headerBg: "bg-rose-50/60",
    dot: "bg-rose-600",
    text: "text-rose-900",
  },
};

export default function OpenAlexFieldsDirectory({
  domains = [],
  domainCount = 0,
  fieldCount = 0,
  loading = false,
  error = "",
}) {
  return (
    <Card>
      <CardHeader
        title={
          fieldCount > 0
            ? `Academic Field Taxonomy (${fieldCount} Fields · ${domainCount} Domains)`
            : "Academic Field Taxonomy"
        }
        subtitle="Browse all supported academic fields grouped by research domain."
        action={
          domains.length > 0 ? (
            <Badge variant="neutral">
              <Layers className="h-3 w-3" />
              {domainCount} Domains
            </Badge>
          ) : null
        }
      />

      {loading ? (
        <div className="flex items-center justify-center gap-2 py-10 text-xs text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-[#0284C7]" />
          Loading academic fields and domains...
        </div>
      ) : error ? (
        <p className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 px-4 py-6 text-center text-xs text-slate-500">
          Unable to load the academic field directory.
        </p>
      ) : domains.length === 0 ? (
        <p className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 px-4 py-6 text-center text-xs text-slate-500">
          No academic fields available.
        </p>
      ) : (
        <div className="mt-4 grid items-start gap-4 md:grid-cols-2">
          {domains.map((domain) => {
            const accent = DOMAIN_ACCENTS[String(domain.domain_id)] || {
              border: "border-slate-200",
              headerBg: "bg-slate-50",
              dot: "bg-slate-500",
              text: "text-slate-900",
            };

            return (
              <section
                key={domain.domain_id}
                className={`overflow-hidden rounded-xl border ${accent.border} bg-white`}
              >
                <div
                  className={`flex items-center justify-between gap-2 border-b ${accent.border} ${accent.headerBg} px-4 py-2.5`}
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${accent.dot}`} />
                    <h3 className={`truncate text-xs font-semibold ${accent.text}`}>
                      {domain.domain_name}
                    </h3>
                  </div>
                  <span className="shrink-0 rounded-full bg-white/80 px-2 py-0.5 text-[10px] font-semibold text-slate-600 ring-1 ring-slate-200/80">
                    {domain.field_count}{" "}
                    {domain.field_count === 1 ? "field" : "fields"}
                  </span>
                </div>

                <ul className="divide-y divide-slate-100">
                  {(domain.fields || []).map((field) => (
                    <li
                      key={field.field_code}
                      className="flex items-center justify-between gap-2 px-4 py-2 text-xs transition hover:bg-slate-50/70"
                    >
                      <span className="font-medium text-slate-800">
                        {field.field_name}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            );
          })}
        </div>
      )}
    </Card>
  );
}
