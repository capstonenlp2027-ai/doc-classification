/**
 * Dynamic, deterministic color palette for research document categories.
 * Harmonized with the QueryLeaf Light Blue workspace theme.
 */
export const CATEGORY_COLOR_PALETTE = [
  "#0284C7", // Sky Blue
  "#0D9488", // Teal
  "#6366F1", // Soft Indigo
  "#F59E0B", // Amber
  "#0EA5E9", // Bright Sky
  "#10B981", // Emerald
  "#8B5CF6", // Violet
  "#EC4899", // Rose
];

export const UNCLASSIFIED_CATEGORY_COLOR = "#94A3B8";

/**
 * Deterministically map any category name/id to a color in CATEGORY_COLOR_PALETTE.
 */
export function getCategoryColor(nameOrId) {
  if (!nameOrId || typeof nameOrId !== "string") {
    return UNCLASSIFIED_CATEGORY_COLOR;
  }
  const normalized = nameOrId.trim().toLowerCase();
  if (!normalized || normalized === "unclassified") {
    return UNCLASSIFIED_CATEGORY_COLOR;
  }

  let hash = 2166136261;
  for (let i = 0; i < normalized.length; i += 1) {
    hash ^= normalized.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const index = (hash >>> 0) % CATEGORY_COLOR_PALETTE.length;
  return CATEGORY_COLOR_PALETTE[index];
}
