import { AlertCircle, CheckCircle2, Clock, Loader2 } from "lucide-react";
import Badge from "./Badge";

const CONFIG = {
  not_generated: {
    label: "Not Generated",
    variant: "neutral",
    icon: Clock,
  },
  processing: {
    label: "Processing",
    variant: "blue",
    icon: Loader2,
    spin: true,
  },
  completed: {
    label: "Completed",
    variant: "success",
    icon: CheckCircle2,
  },
  failed: {
    label: "Failed",
    variant: "danger",
    icon: AlertCircle,
  },
};

export default function EmbeddingStatusBadge({ status = "not_generated" }) {
  const cfg = CONFIG[status] || CONFIG.not_generated;
  const Icon = cfg.icon;

  return (
    <Badge variant={cfg.variant}>
      <Icon className={`h-3 w-3 ${cfg.spin ? "animate-spin" : ""}`} />
      {cfg.label}
    </Badge>
  );
}
