import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const CITATION_TOKEN_REGEX = /[\[【](\d{1,3}(?:\s*,\s*\d{1,3})*)[\]】]/g;

/**
 * Convert validated inline citation markers ([1], [1, 2], 【1】) into
 * internal markdown links (`#cite-N`) so ReactMarkdown renders bold, lists,
 * and GFM tables cleanly while preserving clickable citation buttons anywhere.
 */
function prepareMarkdownWithCitations(answerText, validNumbers = []) {
  if (typeof answerText !== "string" || !answerText) {
    return "";
  }
  const allowed = new Set(
    validNumbers
      .map((n) => Number(n))
      .filter((n) => Number.isInteger(n) && n > 0)
  );
  if (allowed.size === 0) {
    return answerText;
  }

  return answerText.replace(CITATION_TOKEN_REGEX, (fullMatch, group) => {
    const nums = group
      .split(",")
      .map((part) => Number(part.trim()))
      .filter((num) => allowed.has(num));

    if (nums.length === 0) {
      return fullMatch;
    }
    const uniqueNums = Array.from(new Set(nums));
    return uniqueNums.map((num) => `[${num}](#cite-${num})`).join(" ");
  });
}

export default function AnswerWithCitations({
  answer,
  citations = [],
  activeCitation = null,
  onCitationClick,
}) {
  const validNumbers = citations
    .map((c) => c?.citation_number)
    .filter((n) => Number.isInteger(n) && n > 0);

  const markdownContent = prepareMarkdownWithCitations(answer, validNumbers);

  if (!markdownContent) {
    return null;
  }

  return (
    <div className="space-y-2 text-sm leading-relaxed text-slate-800">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => (
            <p className="my-2 leading-relaxed first:mt-0 last:mb-0">
              {children}
            </p>
          ),
          strong: ({ children }) => (
            <strong className="font-semibold text-slate-900">{children}</strong>
          ),
          ul: ({ children }) => (
            <ul className="my-2 list-disc space-y-1 pl-5 text-slate-700">
              {children}
            </ul>
          ),
          ol: ({ children }) => (
            <ol className="my-2 list-decimal space-y-1 pl-5 text-slate-700">
              {children}
            </ol>
          ),
          li: ({ children }) => <li className="leading-relaxed">{children}</li>,
          table: ({ children }) => (
            <div className="my-3 overflow-x-auto rounded-xl border border-slate-200 bg-white">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                {children}
              </table>
            </div>
          ),
          thead: ({ children }) => (
            <thead className="bg-[#F0F9FF] text-left text-[11px] font-semibold uppercase tracking-wide text-[#0369A1]">
              {children}
            </thead>
          ),
          tbody: ({ children }) => (
            <tbody className="divide-y divide-slate-100 bg-white">
              {children}
            </tbody>
          ),
          tr: ({ children }) => (
            <tr className="transition hover:bg-[#F8FAFC]">{children}</tr>
          ),
          th: ({ children }) => <th className="px-3.5 py-2.5">{children}</th>,
          td: ({ children }) => (
            <td className="px-3.5 py-2.5 align-top text-slate-700">
              {children}
            </td>
          ),
          a: ({ href, children, ...props }) => {
            if (typeof href === "string" && href.startsWith("#cite-")) {
              const num = Number(href.slice(6));
              const isActive = activeCitation === num;
              return (
                <button
                  type="button"
                  onClick={() => onCitationClick?.(num)}
                  title={`Jump to source citation [${num}]`}
                  className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 align-baseline text-[11px] font-semibold transition ${
                    isActive
                      ? "bg-[#0284C7] text-white ring-2 ring-[#BAE6FD]"
                      : "bg-[#E0F2FE] text-[#0284C7] ring-1 ring-inset ring-[#BAE6FD] hover:bg-[#BAE6FD]/60"
                  }`}
                >
                  [{num}]
                </button>
              );
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium text-[#0284C7] underline hover:text-[#0369A1]"
                {...props}
              >
                {children}
              </a>
            );
          },
        }}
      >
        {markdownContent}
      </ReactMarkdown>
    </div>
  );
}
