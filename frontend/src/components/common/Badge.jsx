const VARIANT_CLASSES = {
  neutral: "bg-slate-100 text-slate-700 ring-slate-200/80",
  blue: "bg-brand-50 text-brand-700 ring-brand-200/80",
  navy: "bg-navy-800 text-white ring-navy-700",
  success: "bg-emerald-50 text-emerald-700 ring-emerald-200/80",
  warning: "bg-amber-50 text-amber-700 ring-amber-200/80",
  danger: "bg-rose-50 text-rose-700 ring-rose-200/80",
};

export default function Badge({
  children,
  variant = "neutral",
  className = "",
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${
        VARIANT_CLASSES[variant] || VARIANT_CLASSES.neutral
      } ${className}`}
    >
      {children}
    </span>
  );
}
