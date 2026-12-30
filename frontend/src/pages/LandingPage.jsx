import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Cpu,
  FileCheck2,
  FolderKanban,
  Layers,
  Menu,
  MessageSquareText,
  Search,
  Tags,
  UploadCloud,
  X,
} from "lucide-react";
import { APP_INFO } from "../utils/navigation";

const FEATURES = [
  {
    title: "Semantic Search",
    description:
      "Discover relevant research passages by conceptual meaning using meaning-based search, even when exact keywords differ.",
    icon: Search,
    accent: "bg-[#E0F2FE] text-[#0284C7] ring-[#BAE6FD]",
  },
  {
    title: "Hybrid Search",
    description:
      "Combine dense semantic retrieval with exact keyword matching for balanced precision.",
    icon: Layers,
    accent: "bg-[#F0F9FF] text-[#0369A1] ring-[#BAE6FD]",
  },
  {
    title: "Intelligent Document Classification",
    description:
      "Automatically categorize research papers across 26 academic fields and 4 domains with automated topic tagging.",
    icon: Tags,
    accent: "bg-[#E0F2FE] text-[#0284C7] ring-[#BAE6FD]",
  },
  {
    title: "AI Research Assistant",
    description:
      "Ask natural-language questions and receive clear, context-grounded answers synthesized directly from your uploaded papers.",
    icon: MessageSquareText,
    accent: "bg-[#F0F9FF] text-[#0369A1] ring-[#BAE6FD]",
  },
  {
    title: "PDF Document Management",
    description:
      "Upload, organize, inspect, and reprocess academic PDFs with automated page extraction, chunking, and embedding status tracking.",
    icon: FolderKanban,
    accent: "bg-[#E0F2FE] text-[#0284C7] ring-[#BAE6FD]",
  },
  {
    title: "Source-Based Answers",
    description:
      "Verify every generated response with inline [1], [2] references mapped to exact document titles and page ranges.",
    icon: FileCheck2,
    accent: "bg-[#F0F9FF] text-[#0369A1] ring-[#BAE6FD]",
  },
];

const STEPS = [
  {
    step: "01",
    title: "Upload research documents",
    description: "Add academic PDFs up to 20 MB into your private workspace.",
    icon: UploadCloud,
  },
  {
    step: "02",
    title: "Extract and process document content",
    description: "Parse pages, build overlapping chunks, and generate embeddings.",
    icon: Cpu,
  },
  {
    step: "03",
    title: "Discover relevant information through intelligent search",
    description: "Query across papers with semantic, keyword, and hybrid ranking.",
    icon: Search,
  },
  {
    step: "04",
    title: "Ask questions and explore context-grounded answers",
    description: "Inspect classified topics and verify answers with page citations.",
    icon: MessageSquareText,
  },
];

const HERO_SLIDES = [
  {
    src: "/images/hero-stacks.jpg",
    label: "Modern university library bookshelves",
  },
  {
    src: "/images/hero-desk.jpg",
    label: "Academic PDFs and research desk",
  },
  {
    src: "/images/hero-researcher.jpg",
    label: "Researcher analyzing literature",
  },
  {
    src: "/images/hero-library.jpg",
    label: "Students studying with laptops in library",
  },
];

export default function LandingPage() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [activeSlideIndex, setActiveSlideIndex] = useState(0);

  useEffect(() => {
    const id = setInterval(() => {
      setActiveSlideIndex((prev) => (prev + 1) % HERO_SLIDES.length);
    }, 5000);
    return () => clearInterval(id);
  }, []);

  return (
    <div id="top" className="min-h-screen bg-[#F8FAFC] text-[#475569]">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" className="group flex items-center gap-2.5">
            <img
              src="/images/queryleaf-logo.png"
              alt="QueryLeaf logo"
              className="h-8 w-8 shrink-0 object-contain transition group-hover:scale-105"
            />
            <div className="leading-tight">
              <span className="block text-base font-bold tracking-tight text-[#0F172A]">
                {APP_INFO.name}
              </span>
              <span className="hidden text-[10px] font-medium text-[#475569] sm:block">
                Research Intelligence
              </span>
            </div>
          </Link>

          <nav
            aria-label="Primary"
            className="hidden items-center gap-7 text-xs font-medium text-[#475569] md:flex"
          >
            <a href="#top" className="transition hover:text-[#0EA5E9]">
              Home
            </a>
            <a href="#features" className="transition hover:text-[#0EA5E9]">
              Features
            </a>
            <a href="#how-it-works" className="transition hover:text-[#0EA5E9]">
              How It Works
            </a>
            <a href="#about" className="transition hover:text-[#0EA5E9]">
              About
            </a>
          </nav>

          <div className="hidden items-center md:flex">
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0284C7] px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#0369A1]"
            >
              Get Started
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            className="inline-flex items-center justify-center rounded-lg border border-slate-200 p-2 text-[#0F172A] transition hover:bg-[#E0F2FE] md:hidden"
            aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
            aria-expanded={mobileMenuOpen}
          >
            {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {/* Responsive Mobile Drawer */}
        {mobileMenuOpen && (
          <div className="border-t border-slate-200 bg-white px-4 py-4 md:hidden">
            <nav className="flex flex-col space-y-2 text-sm font-medium text-[#475569]">
              <a
                href="#top"
                onClick={() => setMobileMenuOpen(false)}
                className="rounded-lg px-3 py-2 hover:bg-[#E0F2FE] hover:text-[#0369A1]"
              >
                Home
              </a>
              <a
                href="#features"
                onClick={() => setMobileMenuOpen(false)}
                className="rounded-lg px-3 py-2 hover:bg-[#E0F2FE] hover:text-[#0369A1]"
              >
                Features
              </a>
              <a
                href="#how-it-works"
                onClick={() => setMobileMenuOpen(false)}
                className="rounded-lg px-3 py-2 hover:bg-[#E0F2FE] hover:text-[#0369A1]"
              >
                How It Works
              </a>
              <a
                href="#about"
                onClick={() => setMobileMenuOpen(false)}
                className="rounded-lg px-3 py-2 hover:bg-[#E0F2FE] hover:text-[#0369A1]"
              >
                About
              </a>
              <div className="flex items-center pt-2">
                <Link
                  to="/dashboard"
                  onClick={() => setMobileMenuOpen(false)}
                  className="flex-1 rounded-lg bg-[#0284C7] py-2 text-center text-xs font-semibold text-white hover:bg-[#0369A1]"
                >
                  Get Started
                </Link>
              </div>
            </nav>
          </div>
        )}
      </header>

      <main>
        {/* Hero Section with animated multi-image slideshow behind directional scrim */}
        <section className="relative flex min-h-[82vh] flex-col justify-between overflow-hidden bg-[#F8FAFC]">
          {/* Background Slideshow Layer */}
          <div aria-hidden="true" className="pointer-events-none absolute inset-0">
            {HERO_SLIDES.map((slide, idx) => {
              const isActive = idx === activeSlideIndex;
              return (
                <div
                  key={slide.src}
                  className={`absolute inset-0 transition-opacity duration-1000 ease-in-out ${
                    isActive ? "opacity-100" : "opacity-0"
                  }`}
                >
                  <img
                    src={slide.src}
                    alt={slide.label}
                    className={`h-full w-full object-cover object-center transition-transform duration-[5000ms] ease-out ${
                      isActive ? "scale-105" : "scale-100"
                    }`}
                  />
                </div>
              );
            })}
          </div>

          {/* Directional Readability Gradient Scrim */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 z-10 bg-gradient-to-r from-[#F8FAFC]/95 via-[#F0F9FF]/85 to-[#F8FAFC]/15"
          />

          {/* Smooth Bottom Gradient Fade into Platform Capabilities */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 bottom-0 z-10 h-28 bg-gradient-to-t from-white via-white/60 to-transparent"
          />

          {/* Stationary Foreground Content */}
          <div className="relative z-20 mx-auto my-auto w-full max-w-6xl px-4 py-20 sm:px-6 lg:py-24">
            <div className="animate-fade-up max-w-2xl">
              <div className="inline-flex items-center gap-2 rounded-full border border-[#BAE6FD] bg-[#E0F2FE] px-3 py-1 text-[11px] font-semibold text-[#0369A1]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#0EA5E9]" />
                {APP_INFO.name} · Academic Research Workspace
              </div>

              <h1 className="mt-5 text-3xl font-bold tracking-tight text-[#0F172A] sm:text-5xl sm:leading-[1.12]">
                Your Research. One Intelligent Search.
              </h1>

              <p className="mt-5 max-w-xl text-sm leading-relaxed text-slate-700 sm:text-base">
                Explore academic documents, discover meaningful insights, and get
                reliable answers from your research papers with intelligent document
                search and AI-powered assistance.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3">
                <Link
                  to="/dashboard"
                  className="inline-flex items-center gap-2 rounded-lg bg-[#0284C7] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0369A1]"
                >
                  Get Started
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </div>
            </div>
          </div>

          {/* Understated Slide Indicator Dots */}
          <div className="relative z-20 flex items-center justify-center gap-2 pb-5">
            {HERO_SLIDES.map((slide, idx) => {
              const isActive = idx === activeSlideIndex;
              return (
                <button
                  key={slide.src}
                  type="button"
                  onClick={() => setActiveSlideIndex(idx)}
                  aria-label={`Show slide ${idx + 1}: ${slide.label}`}
                  aria-pressed={isActive}
                  className={`h-2 rounded-full transition-all duration-300 ${
                    isActive
                      ? "w-6 bg-[#0284C7]"
                      : "w-2 bg-[#0284C7]/25 hover:bg-[#0EA5E9]/60"
                  }`}
                />
              );
            })}
          </div>
        </section>

        {/* Features Section (6 Capabilities) */}
        <section id="features" className="bg-white py-16 sm:py-20">
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="max-w-2xl">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#0284C7]">
                Platform Capabilities
              </span>
              <h2 className="mt-2 text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
                Built for Focused Academic Discovery
              </h2>
              <p className="mt-2.5 text-sm text-[#475569]">
                Everything needed to ingest, organize, classify, and interrogate your
                research PDF collection in one place.
              </p>
            </div>

            <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {FEATURES.map((feat) => {
                const Icon = feat.icon;
                return (
                  <div
                    key={feat.title}
                    className="flex h-full flex-col rounded-xl border border-slate-200/80 bg-white p-6 transition hover:border-sky-200 hover:shadow-sm"
                  >
                    <div
                      className={`inline-flex h-9 w-9 items-center justify-center rounded-lg ring-1 ring-inset ${feat.accent}`}
                    >
                      <Icon className="h-4 w-4" />
                    </div>
                    <h3 className="mt-4 text-base font-semibold text-[#0F172A]">
                      {feat.title}
                    </h3>
                    <p className="mt-2 text-xs leading-relaxed text-[#475569] sm:text-sm">
                      {feat.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* How It Works */}
        <section
          id="how-it-works"
          className="border-y border-slate-200/80 bg-[#F8FAFC] py-14 sm:py-16"
        >
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="max-w-2xl">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#0284C7]">
                Workflow
              </span>
              <h2 className="mt-1.5 text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
                How It Works
              </h2>
              <p className="mt-2 text-sm text-[#475569]">
                A structured pipeline from raw PDF upload to verifiable answers.
              </p>
            </div>

            <div className="mt-8 grid divide-y divide-slate-200/90 overflow-hidden rounded-xl border border-slate-200/90 border-t-2 border-t-sky-500/70 bg-white lg:grid-cols-4 lg:divide-x lg:divide-y-0">
              {STEPS.map((item, idx) => {
                const Icon = item.icon;
                return (
                  <div key={item.step} className="relative flex flex-col p-6">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-semibold text-[#0284C7]">
                        {item.step}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <Icon className="h-4 w-4 text-[#0EA5E9]" />
                        {idx < STEPS.length - 1 && (
                          <ArrowRight className="hidden h-3.5 w-3.5 text-sky-400 lg:inline" />
                        )}
                      </div>
                    </div>
                    <h3 className="mt-4 text-sm font-semibold leading-snug text-[#0F172A]">
                      {item.title}
                    </h3>
                    <p className="mt-2 text-xs leading-relaxed text-[#475569]">
                      {item.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* About QueryLeaf */}
        <section id="about" className="bg-[#F8FAFC] py-16 sm:py-20">
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="grid items-center gap-10 border-t border-slate-200/90 pt-10 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <span className="text-xs font-semibold uppercase tracking-wider text-[#0284C7]">
                  About {APP_INFO.name}
                </span>
                <h2 className="mt-2 text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
                  One Unified Workspace for Research Intelligence
                </h2>
                <p className="mt-4 text-sm leading-relaxed text-[#475569] sm:text-base">
                  QueryLeaf transforms the way you explore academic research by bringing
                  document management, intelligent search, document classification, and
                  AI-assisted research into one unified workspace.
                </p>
              </div>

              <div className="lg:col-span-5">
                <dl className="divide-y divide-slate-200/90 rounded-lg border border-slate-200/90 bg-white">
                  <div className="flex items-center justify-between px-4 py-3 text-xs">
                    <dt className="font-semibold text-[#0F172A]">Document Ingestion</dt>
                    <dd className="text-[#475569]">Private storage &amp; chunking</dd>
                  </div>
                  <div className="flex items-center justify-between px-4 py-3 text-xs">
                    <dt className="font-semibold text-[#0F172A]">Hybrid Retrieval</dt>
                    <dd className="text-[#475569]">Semantic + keyword fusion</dd>
                  </div>
                  <div className="flex items-center justify-between px-4 py-3 text-xs">
                    <dt className="font-semibold text-[#0F172A]">Taxonomy Tagging</dt>
                    <dd className="text-[#475569]">26 academic fields</dd>
                  </div>
                  <div className="flex items-center justify-between px-4 py-3 text-xs">
                    <dt className="font-semibold text-[#0F172A]">Source Traceability</dt>
                    <dd className="text-[#475569]">Inline page-level citations</dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>
        </section>

        {/* Call-to-Action */}
        <section className="border-y border-sky-100 bg-[#F0F9FF] py-16">
          <div className="mx-auto max-w-4xl px-4 text-center sm:px-6">
            <h2 className="text-2xl font-bold tracking-tight text-[#0F172A] sm:text-3xl">
              Ready to Explore Your Research Differently?
            </h2>
            <p className="mx-auto mt-3 max-w-xl text-sm leading-relaxed text-[#475569] sm:text-base">
              Bring your research documents together and discover the information that
              matters.
            </p>
            <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-lg bg-[#0284C7] px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#0369A1]"
              >
                Get Started
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
          <div className="flex flex-col justify-between gap-8 md:flex-row md:items-start">
            <div className="max-w-xs">
              <Link to="/" className="flex items-center gap-2.5">
                <img
                  src="/images/queryleaf-logo.png"
                  alt="QueryLeaf logo"
                  className="h-8 w-8 shrink-0 object-contain"
                />
                <span className="text-sm font-bold text-[#0F172A]">
                  {APP_INFO.name}
                </span>
              </Link>
              <p className="mt-3 text-xs leading-relaxed text-[#475569]">
                {APP_INFO.subtitle}. Semantic search, document classification, and
                source-grounded research assistance.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-8 text-xs sm:gap-12">
              <div>
                <p className="font-semibold text-[#0F172A]">Workspace</p>
                <ul className="mt-3 space-y-2 text-[#475569]">
                  <li>
                    <Link to="/dashboard" className="transition hover:text-[#0EA5E9]">
                      Dashboard
                    </Link>
                  </li>
                  <li>
                    <Link to="/documents" className="transition hover:text-[#0EA5E9]">
                      My Documents
                    </Link>
                  </li>
                  <li>
                    <Link to="/search" className="transition hover:text-[#0EA5E9]">
                      Semantic Search
                    </Link>
                  </li>
                </ul>
              </div>
              <div>
                <p className="font-semibold text-[#0F172A]">Capabilities</p>
                <ul className="mt-3 space-y-2 text-[#475569]">
                  <li>
                    <Link
                      to="/classification"
                      className="transition hover:text-[#0EA5E9]"
                    >
                      Classification
                    </Link>
                  </li>
                  <li>
                    <Link to="/assistant" className="transition hover:text-[#0EA5E9]">
                      Research Assistant
                    </Link>
                  </li>
                  <li>
                    <Link to="/settings" className="transition hover:text-[#0EA5E9]">
                      Settings
                    </Link>
                  </li>
                </ul>
              </div>
            </div>
          </div>

          <div className="mt-8 flex flex-col items-center justify-between gap-2 border-t border-slate-100 pt-6 text-[11px] text-slate-500 sm:flex-row">
            <p>© {new Date().getFullYear()} {APP_INFO.name}. All rights reserved.</p>
            <div className="flex items-center gap-4">
              <a href="#features" className="transition hover:text-[#0EA5E9]">
                Features
              </a>
              <a href="#how-it-works" className="transition hover:text-[#0EA5E9]">
                How It Works
              </a>
              <a href="#about" className="transition hover:text-[#0EA5E9]">
                About
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
