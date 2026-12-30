import { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Info,
  Layers,
  Tags,
} from "lucide-react";
import Badge from "../common/Badge";
import {
  getTopCandidateFields,
  isLowMarginPrediction,
} from "../../utils/openalexPresentationHelpers";

const DOMAIN_BADGE_STYLE = {
  "1": "bg-emerald-50 text-emerald-700 ring-emerald-200/80",
  "2": "bg-amber-50 text-amber-800 ring-amber-200/80",
  "3": "bg-blue-50 text-blue-700 ring-blue-200/80",
  "4": "bg-rose-50 text-rose-700 ring-rose-200/80",
};

function ScoreRow({ item, percentage = 0, isPredicted = false }) {
  const safePct = Math.max(0, Math.min(100, Number(percentage) || 0));
  const domainStyle =
    DOMAIN_BADGE_STYLE[String(item.domain_id)] ||
    "bg-slate-100 text-slate-700 ring-slate-200/80";

  return (
    <div
      className={`rounded-lg border px-3 py-2.5 transition ${
        isPredicted
          ? "border-[#BAE6FD] bg-[#F0F9FF]/70"
          : "border-slate-200/80 bg-white"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <span
            className={`inline-flex h-5 min-w-[24px] shrink-0 items-center justify-center rounded px-1 font-mono text-[10px] font-semibold ${
              isPredicted
                ? "bg-[#0284C7] text-white"
                : "bg-slate-100 text-slate-600"
            }`}
          >
            #{item.rank}
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className={`truncate ${
                  isPredicted
                    ? "font-semibold text-slate-900"
                    : "font-medium text-slate-800"
                }`}
              >
                {item.field_name}
              </span>
              {isPredicted && <Badge variant="blue">Predicted</Badge>}
            </div>
            <div className="mt-0.5 flex items-center gap-1.5">
              <span
                className={`inline-flex items-center rounded-full px-2 py-0 text-[10px] font-medium ring-1 ring-inset ${domainStyle}`}
              >
                {item.domain_name}
              </span>
            </div>
          </div>
        </div>

        <div className="shrink-0 text-right">
          <span className="block text-[10px] font-medium uppercase tracking-wide text-slate-400">
            Match Score
          </span>
          <span
            className={`font-mono text-sm font-bold tabular-nums ${
              isPredicted ? "text-[#0284C7]" : "text-slate-700"
            }`}
          >
            {safePct}%
          </span>
        </div>
      </div>

      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className="h-full rounded-full bg-[#0284C7] transition-all duration-300"
          style={{ width: `${safePct}%` }}
        />
      </div>
    </div>
  );
}

export default function OpenAlexScoresPanel({
  prediction,
  matchPercentages = {},
}) {
  const [showAll, setShowAll] = useState(false);

  if (!prediction) return null;

  const rankedFields = Array.isArray(prediction.ranked_fields)
    ? prediction.ranked_fields
    : [];
  const topThreeCandidates = getTopCandidateFields(prediction, 3);
  const topAlternatives = rankedFields.slice(3, 8);

  const lowMargin = isLowMarginPrediction(prediction);
  const topPct = Math.max(
    0,
    Math.min(
      100,
      Number(matchPercentages[prediction.predicted_field_code] ?? 0)
    )
  );

  const predictedDomainStyle =
    DOMAIN_BADGE_STYLE[String(prediction.predicted_domain_id)] ||
    "bg-slate-100 text-slate-700 ring-slate-200/80";

  return (
    <div className="space-y-5">
      {/* Top Predicted Research Field Summary */}
      <div
        className={`flex flex-col gap-4 rounded-xl border p-4 sm:flex-row sm:items-center sm:justify-between ${
          lowMargin
            ? "border-amber-200 bg-amber-50/30"
            : "border-[#BAE6FD] bg-[#F0F9FF]/70"
        }`}
      >
        <div className="flex items-start gap-3">
          <div
            className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl text-white ${
              lowMargin ? "bg-amber-600" : "bg-[#0284C7]"
            }`}
          >
            <Tags className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Predicted Research Field
            </p>
            <p className="mt-0.5 text-lg font-bold leading-snug text-slate-900">
              {prediction.predicted_field_name}
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${predictedDomainStyle}`}
              >
                <Layers className="h-3 w-3" />
                {prediction.predicted_domain_name}
              </span>
              {lowMargin && <Badge variant="warning">Low Confidence</Badge>}
            </div>
          </div>
        </div>

        <div
          className={`flex min-w-[130px] shrink-0 flex-col items-start rounded-lg border bg-white px-4 py-2.5 sm:items-end ${
            lowMargin ? "border-amber-200" : "border-[#BAE6FD]"
          }`}
        >
          <span
            className={`text-[10px] font-semibold uppercase tracking-wide ${
              lowMargin ? "text-amber-700" : "text-[#0369A1]"
            }`}
          >
            Match Score
          </span>
          <span
            className={`font-mono text-2xl font-bold tabular-nums ${
              lowMargin ? "text-amber-700" : "text-[#0284C7]"
            }`}
          >
            {topPct}%
          </span>
          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              className="h-full rounded-full bg-[#0284C7] transition-all duration-300"
              style={{ width: `${topPct}%` }}
            />
          </div>
        </div>
      </div>

      {/* Low-Confidence Warning — shown ONLY when top decision score < 0 */}
      {lowMargin && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs leading-relaxed text-amber-950"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div className="space-y-1">
            <p className="font-semibold text-amber-900">Low Confidence</p>
            <p className="text-amber-900/90">
              No strong academic match found. This text may be interdisciplinary
              or outside standard research topics—showing the closest relative
              fields below.
            </p>
          </div>
        </div>
      )}

      {/* Top 3 Candidate Fields Highlight */}
      {topThreeCandidates.length > 0 && (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-slate-800">
              Top 3 Candidate Fields
            </h3>
            <span className="text-[11px] text-slate-400">
              Interdisciplinary research may overlap multiple fields
            </span>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-3">
            {topThreeCandidates.map((item, idx) => {
              const isTop = idx === 0;
              const domainStyle =
                DOMAIN_BADGE_STYLE[String(item.domain_id)] ||
                "bg-slate-100 text-slate-700 ring-slate-200/80";

              return (
                <div
                  key={item.field_code}
                  className={`flex flex-col justify-between gap-3 rounded-xl border p-3 text-xs transition ${
                    isTop
                      ? lowMargin
                        ? "border-amber-300 bg-amber-50/40"
                        : "border-[#BAE6FD] bg-[#F0F9FF]/70"
                      : "border-slate-200 bg-white"
                  }`}
                >
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex h-5 min-w-[26px] items-center justify-center rounded px-1.5 font-mono text-[10px] font-bold ${
                          isTop
                            ? "bg-[#0284C7] text-white"
                            : "bg-slate-100 text-slate-700"
                        }`}
                      >
                        #{item.rank}
                      </span>
                    </div>
                    <p className="font-semibold leading-snug text-slate-900">
                      {item.field_name}
                    </p>
                    <span
                      className={`inline-flex items-center rounded-full px-2 py-0 text-[10px] font-medium ring-1 ring-inset ${domainStyle}`}
                    >
                      {item.domain_name}
                    </span>
                  </div>

                  <div className="space-y-2 border-t border-slate-100 pt-2">
                    <div className="flex items-baseline justify-between">
                      <span className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
                        Match Score
                      </span>
                      <span className="font-mono text-sm font-bold tabular-nums text-[#0284C7]">
                        {Math.max(
                          0,
                          Math.min(
                            100,
                            Number(matchPercentages[item.field_code] ?? 0)
                          )
                        )}
                        %
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-[#0284C7] transition-all duration-300"
                        style={{
                          width: `${Math.max(
                            0,
                            Math.min(
                              100,
                              Number(matchPercentages[item.field_code] ?? 0)
                            )
                          )}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Alternative Fields (#4-#8) */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-slate-800">
            Other Matching Fields
          </h3>
          <span className="text-[11px] text-slate-400">
            Higher score indicates a stronger match
          </span>
        </div>

        {topAlternatives.length > 0 ? (
          <div className="space-y-2">
            {topAlternatives.map((item) => (
              <ScoreRow
                key={item.field_code}
                item={item}
                percentage={matchPercentages[item.field_code] ?? 0}
              />
            ))}
          </div>
        ) : (
          <p className="rounded-lg bg-slate-50 px-3 py-4 text-center text-xs text-slate-500">
            No alternative fields returned.
          </p>
        )}
      </div>

      {/* Expandable All 26 Ranked Fields */}
      {rankedFields.length > 0 && (
        <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3">
          <button
            type="button"
            onClick={() => setShowAll((prev) => !prev)}
            aria-expanded={showAll}
            className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-xs font-semibold text-slate-700 transition hover:bg-white hover:text-slate-900"
          >
            <span>
              {showAll ? "Hide" : "View"} all {rankedFields.length} ranked
              academic fields
            </span>
            {showAll ? (
              <ChevronUp className="h-4 w-4 text-slate-500" />
            ) : (
              <ChevronDown className="h-4 w-4 text-slate-500" />
            )}
          </button>

          {showAll && (
            <div className="mt-3 max-h-[420px] space-y-2 overflow-y-auto pr-1">
              {rankedFields.map((item) => (
                <ScoreRow
                  key={item.field_code}
                  item={item}
                  percentage={matchPercentages[item.field_code] ?? 0}
                  isPredicted={
                    item.field_code === prediction.predicted_field_code
                  }
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Score Interpretation Note */}
      <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-[#F8FAFC] px-3.5 py-2.5 text-[11px] leading-relaxed text-slate-600">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#0284C7]" />
        <p>
          <strong className="text-slate-800">About Match Scores:</strong>{" "}
          Percentages reflect relative alignment across academic fields based on
          the input text. Texts outside standard research topics are flagged as
          low confidence.
        </p>
      </div>
    </div>
  );
}
