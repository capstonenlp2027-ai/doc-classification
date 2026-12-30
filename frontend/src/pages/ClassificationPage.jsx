import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  RotateCcw,
  Sparkles,
  Tags,
} from "lucide-react";
import Card, { CardHeader } from "../components/common/Card";
import Badge from "../components/common/Badge";
import EmptyState from "../components/common/EmptyState";
import OpenAlexScoresPanel from "../components/classification/OpenAlexScoresPanel";
import {
  MAX_OPENALEX_ABSTRACT_CHARS,
  fetchOpenAlexModelStatus,
  getActiveOpenAlexModelLabel,
  predictOpenAlexField,
} from "../services/openalexClassificationService";

/**
 * Compute numerically stable softmax percentages (0-100) over ranked fields
 * so users see intuitive relative match percentages instead of raw signed margins.
 */
function computeSoftmaxPercentages(rankedFields) {
  if (!Array.isArray(rankedFields) || rankedFields.length === 0) {
    return {};
  }
  const validScores = rankedFields.map((item) =>
    typeof item?.decision_score === "number" &&
    Number.isFinite(item.decision_score)
      ? item.decision_score
      : null
  );
  const finiteScores = validScores.filter((s) => s !== null);
  if (finiteScores.length === 0) {
    return {};
  }

  const maxScore = Math.max(...finiteScores);
  const exps = validScores.map((s) => (s !== null ? Math.exp(s - maxScore) : 0));
  const sum = exps.reduce((acc, val) => acc + val, 0);
  if (sum <= 0 || !Number.isFinite(sum)) {
    return {};
  }

  const percentages = {};
  rankedFields.forEach((item, idx) => {
    if (item?.field_code && validScores[idx] !== null) {
      const pct = Math.round((exps[idx] / sum) * 100);
      percentages[item.field_code] = Math.max(0, Math.min(100, pct));
    }
  });
  return percentages;
}

export default function ClassificationPage() {
  // Live model status
  const [modelStatus, setModelStatus] = useState(null);
  const [metaLoading, setMetaLoading] = useState(true);
  const [metaError, setMetaError] = useState("");

  // Abstract input & prediction state
  const [abstractText, setAbstractText] = useState("");
  const [predicting, setPredicting] = useState(false);
  const [inputError, setInputError] = useState("");
  const [apiError, setApiError] = useState("");
  const [prediction, setPrediction] = useState(null);

  const loadMetadata = useCallback(async () => {
    setMetaLoading(true);
    setMetaError("");
    try {
      const statusData = await fetchOpenAlexModelStatus();
      setModelStatus(statusData?.data || null);
    } catch (err) {
      setModelStatus(null);
      setMetaError(
        err?.message || "Could not load classification service status."
      );
    } finally {
      setMetaLoading(false);
    }
  }, []);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  const maxChars =
    modelStatus?.max_abstract_chars || MAX_OPENALEX_ABSTRACT_CHARS;
  const charCount = abstractText.length;
  const isOverLimit = charCount > maxChars;
  const modelReady = Boolean(modelStatus?.model_loaded);

  const handleClassify = async (e) => {
    e.preventDefault();
    if (predicting) return;
    setInputError("");
    setApiError("");

    const trimmed = abstractText.trim();
    if (!trimmed) {
      setInputError("Please enter or paste a research paper abstract.");
      return;
    }
    if (trimmed.length > maxChars) {
      setInputError(
        `Abstract exceeds the ${maxChars.toLocaleString()}-character limit.`
      );
      return;
    }
    if (!/[A-Za-z0-9]{2,}/.test(trimmed)) {
      setInputError("Abstract must contain meaningful alphanumeric text.");
      return;
    }

    setPredicting(true);
    try {
      const res = await predictOpenAlexField(trimmed);
      setPrediction(res?.data || null);
    } catch (err) {
      setPrediction(null);
      setApiError(
        err.message || "Classification request failed."
      );
    } finally {
      setPredicting(false);
    }
  };

  const handleClear = () => {
    if (predicting) return;
    setAbstractText("");
    setInputError("");
    setApiError("");
    setPrediction(null);
  };

  return (
    <div className="space-y-6">
      {/* Clean Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Academic Field Classification
          </h2>
          <p className="text-xs text-slate-500">
            Categorize research paper abstracts across 26 academic fields and 4 domains
          </p>
        </div>
        <button
          type="button"
          onClick={loadMetadata}
          disabled={metaLoading}
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:opacity-50"
        >
          <RotateCcw
            className={`h-3.5 w-3.5 ${metaLoading ? "animate-spin" : ""}`}
          />
          Refresh
        </button>
      </div>

      {metaError && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{metaError}</span>
        </div>
      )}

      {!metaLoading && !metaError && !modelReady && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <span>
            The classification service is currently unavailable (
            <code>{modelStatus?.status || "not_loaded"}</code>). Please check
            that the backend service is running and try again.
          </span>
        </div>
      )}

      {/* Main Grid: Abstract Input + OpenAlex Prediction Results */}
      <section className="grid gap-6 lg:grid-cols-5">
        {/* Abstract Input Card */}
        <Card className="space-y-4 lg:col-span-2">
          <CardHeader
            title="Classify Research Abstract"
            subtitle="Paste a research paper abstract to identify its primary academic field and related topics."
          />

          <form onSubmit={handleClassify} className="space-y-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label
                  htmlFor="openalex-abstract-textarea"
                  className="font-medium text-slate-700"
                >
                  Research Paper Abstract
                </label>
                <span
                  className={`tabular-nums text-[11px] ${
                    isOverLimit
                      ? "font-semibold text-rose-600"
                      : "text-slate-400"
                  }`}
                >
                  {charCount.toLocaleString()} / {maxChars.toLocaleString()}{" "}
                  chars
                </span>
              </div>
              <textarea
                id="openalex-abstract-textarea"
                rows={11}
                value={abstractText}
                disabled={predicting}
                onChange={(e) => {
                  setAbstractText(e.target.value);
                  if (inputError) setInputError("");
                  if (apiError) setApiError("");
                }}
                placeholder="Paste the original research paper abstract here..."
                className={`input-field resize-y leading-relaxed ${
                  isOverLimit
                    ? "border-rose-400 focus:border-rose-500 focus:ring-rose-100"
                    : ""
                } disabled:cursor-not-allowed disabled:bg-slate-50`}
              />
            </div>

            {inputError && (
              <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                <span>{inputError}</span>
              </div>
            )}

            {apiError && (
              <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-600" />
                <span>{apiError}</span>
              </div>
            )}

            <div className="flex items-center gap-2">
              <button
                type="submit"
                disabled={predicting || isOverLimit || !modelReady}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-[#0284C7] px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition hover:bg-[#0369A1] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {predicting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Classifying...
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" />
                    Classify Abstract
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleClear}
                disabled={predicting || (!abstractText && !prediction)}
                className="rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Clear
              </button>
            </div>
          </form>

          {/* Manual abstract note */}
          <div className="flex items-start gap-2.5 rounded-lg border border-slate-200/80 bg-[#F8FAFC] p-3 text-[11px] leading-relaxed text-slate-600">
            <FileText className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
            <div>
              <p className="font-semibold text-slate-800">
                Quick Abstract Classification
              </p>
              <p className="mt-0.5">
                Paste any research paper abstract above to test classification
                without uploading a PDF.
              </p>
            </div>
          </div>
        </Card>

        {/* Prediction Results Card */}
        <Card className="space-y-5 lg:col-span-3">
          <CardHeader
            title="Classification Results"
            subtitle="Submit an abstract to view the predicted field and ranked matches."
            action={
              prediction ? (
                <Badge variant="success">Live Prediction</Badge>
              ) : (
                <Badge variant="neutral">Awaiting Input</Badge>
              )
            }
          />

          {predicting ? (
            <div className="flex flex-col items-center justify-center gap-2 py-20 text-slate-500">
              <Loader2 className="h-6 w-6 animate-spin text-[#0284C7]" />
              <p className="text-xs font-medium">
                Analyzing abstract across 26 academic fields...
              </p>
            </div>
          ) : prediction ? (
            <OpenAlexScoresPanel
              prediction={prediction}
              matchPercentages={computeSoftmaxPercentages(
                prediction.ranked_fields
              )}
            />
          ) : (
            <EmptyState
              icon={Tags}
              title="Ready to classify research abstracts"
              description="Paste a research paper abstract and click Classify Abstract to see the best-matching academic fields and confidence ranking."
            />
          )}
        </Card>
      </section>
    </div>
  );
}
