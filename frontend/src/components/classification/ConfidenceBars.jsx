import { CATEGORY_COLOR_MAP } from "../../utils/categoryTheme";
import { formatPercent } from "../../utils/formatters";

/**
 * Renders horizontal probability bars strictly in the order supplied by the API.
 * Supports live prediction rows (`{ category_code, category_name, probability }`)
 * as well as legacy `{ code, score }` entries.
 */
export default function ConfidenceBars({ scores = [] }) {
  if (!scores.length) {
    return (
      <p className="rounded-lg bg-slate-50 px-3 py-4 text-center text-xs text-slate-500">
        No class probability scores available.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      {scores.map((item, idx) => {
        const code = item.category_code ?? item.code;
        const name = item.category_name ?? code ?? "Category";
        const value = item.probability ?? item.score ?? 0;
        const color = CATEGORY_COLOR_MAP[code] || "#1d4ed8";
        const widthPct = Math.max(2, Math.min(100, value * 100));
        const isTop = idx === 0;

        return (
          <div key={code} className="space-y-1">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span
                className={
                  isTop
                    ? "font-semibold text-slate-900"
                    : "font-medium text-slate-700"
                }
              >
                {code}{" "}
                <span className="font-normal text-slate-500">— {name}</span>
              </span>
              <span
                className={`tabular-nums ${
                  isTop
                    ? "font-bold text-navy-800"
                    : "font-semibold text-slate-600"
                }`}
              >
                {formatPercent(value)}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${widthPct}%`,
                  backgroundColor: color,
                  opacity: isTop ? 1 : 0.72,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
