import { AlertCircle, CheckCircle2, Loader2, UploadCloud } from "lucide-react";
import Badge from "./Badge";

const CONFIG = {
  ready: {
    label: "Indexed",
    variant: "success",
    icon: CheckCircle2,
  },
  processing: {
    label: "Processing",
    variant: "blue",
    icon: Loader2,
    spin: true,
  },
  uploaded: {
    label: "Uploaded",
    variant: "neutral",
    icon: UploadCloud,
  },
  failed: {
    label: "Failed",
    variant: "danger",
    icon: AlertCircle,
  },
};

export default function StatusBadge({ status }) {
  const cfg = CONFIG[status] || CONFIG.uploaded;
  const Icon = cfg.icon;

  return (
    <Badge variant={cfg.variant}>
      <Icon className={`h-3 w-3 ${cfg.spin ? "animate-spin" : ""}`} />
      {cfg.label}
    </Badge>
  );
}
