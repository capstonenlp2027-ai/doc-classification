/**
 * Visual color tokens for the 9 configured arXiv research categories.
 * Contains UI styling metadata only (no records, counts, or mock data).
 */
export const CATEGORY_COLOR_MAP = {
  "cs.LG": "#1d4ed8",
  "cs.CL": "#0f766e",
  "cs.CV": "#4338ca",
  "cs.CR": "#b45309",
  "cs.SE": "#0369a1",
  "cs.DB": "#6d28d9",
  "cs.RO": "#be123c",
  "quant-ph": "#334155",
  "q-bio.QM": "#15803d",
};

export function getCategoryColor(code, fallback = "#64748b") {
  return CATEGORY_COLOR_MAP[code] || fallback;
}
