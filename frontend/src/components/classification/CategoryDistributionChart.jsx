import { Doughnut, Bar } from "react-chartjs-2";
import { CHART_FONT_FAMILY } from "../../utils/chartSetup";
import { getCategoryColor } from "../../utils/categoryColors";

export default function CategoryDistributionChart({
  documents = [],
  variant = "doughnut",
  heightClass = "h-64",
}) {
  if (!documents.length) {
    return (
      <div
        className={`flex ${heightClass} items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-4 text-center text-xs text-slate-500`}
      >
        No documents uploaded yet.
      </div>
    );
  }

  const counts = {};
  documents.forEach((doc) => {
    const code = doc.category?.name || "Unclassified";
    counts[code] = (counts[code] || 0) + 1;
  });

  const labels = Object.keys(counts);
  const values = Object.values(counts);
  const colors = labels.map((code) => getCategoryColor(code));

  const data = {
    labels,
    datasets: [
      {
        label: "Documents",
        data: values,
        backgroundColor: colors,
        borderColor: "#ffffff",
        borderWidth: variant === "doughnut" ? 2 : 0,
        borderRadius: variant === "bar" ? 6 : 0,
        maxBarThickness: 36,
      },
    ],
  };

  if (variant === "bar") {
    const options = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0f172a",
          titleFont: { family: CHART_FONT_FAMILY, size: 12 },
          bodyFont: { family: CHART_FONT_FAMILY, size: 12 },
          padding: 10,
          cornerRadius: 8,
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: "#475569",
            font: { family: CHART_FONT_FAMILY, size: 11 },
          },
        },
        y: {
          beginAtZero: true,
          ticks: {
            stepSize: 1,
            color: "#64748b",
            font: { family: CHART_FONT_FAMILY, size: 11 },
          },
          grid: { color: "#f1f5f9" },
        },
      },
    };

    return (
      <div className={heightClass}>
        <Bar data={data} options={options} />
      </div>
    );
  }

  const options = {
    responsive: true,
    maintainAspectRatio: false,
    cutout: "68%",
    plugins: {
      legend: {
        position: "right",
        labels: {
          boxWidth: 10,
          boxHeight: 10,
          usePointStyle: true,
          pointStyle: "circle",
          padding: 12,
          color: "#334155",
          font: { family: CHART_FONT_FAMILY, size: 11 },
        },
      },
      tooltip: {
        backgroundColor: "#0f172a",
        titleFont: { family: CHART_FONT_FAMILY, size: 12 },
        bodyFont: { family: CHART_FONT_FAMILY, size: 12 },
        padding: 10,
        cornerRadius: 8,
      },
    },
  };

  return (
    <div className={heightClass}>
      <Doughnut data={data} options={options} />
    </div>
  );
}
