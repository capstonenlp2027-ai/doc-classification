import Card from "./Card";

export default function StatCard({
  label,
  value,
  sublabel,
  icon: Icon,
  accent = "bg-brand-50 text-brand-600",
  badge,
}) {
  return (
    <Card hover className="flex flex-col justify-between">
      <div className="flex items-start justify-between gap-3">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-500">
          {label}
        </span>
        {Icon && (
          <div className={`rounded-lg p-2 ${accent}`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>

      <div className="mt-3 flex items-baseline justify-between gap-2">
        <span className="text-2xl font-bold tracking-tight text-slate-900">
          {value}
        </span>
        {badge}
      </div>

      {sublabel && (
        <p className="mt-1.5 text-xs text-slate-500">{sublabel}</p>
      )}
    </Card>
  );
}
