import { getCategoryColor } from "../../utils/categoryColors";

export default function CategoryBadge({ code, name, showName = false }) {
  const color = getCategoryColor(code || name);

  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-xs font-medium text-slate-700"
      title={name || code}
    >
      <span
        className="h-2 w-2 shrink-0 rounded-full"
        style={{ backgroundColor: color }}
      />
      <span>{code}</span>
      {showName && name && (
        <span className="hidden text-slate-400 sm:inline">· {name}</span>
      )}
    </span>
  );
}
