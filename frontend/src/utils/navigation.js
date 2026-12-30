import {
  BookOpen,
  FileText,
  Layers,
  LayoutDashboard,
  MessageSquareText,
  Search,
  Settings,
  Tags,
} from "lucide-react";

export const APP_INFO = {
  name: "QueryLeaf",
  subtitle: "Academic Research Intelligence",
  phaseLabel: "Connected Research Workspace",
};

export const NAV_ITEMS = [
  {
    path: "/dashboard",
    label: "Dashboard",
    title: "Dashboard Overview",
    subtitle: "Workspace summary, recent uploads, and category distribution",
    icon: LayoutDashboard,
  },
  {
    path: "/documents",
    label: "My Documents",
    title: "My Documents",
    subtitle: "Manage uploaded research PDFs, categories, and indexing status",
    icon: FileText,
  },
  {
    path: "/search",
    label: "Semantic Search",
    title: "Semantic & Hybrid Search",
    subtitle: "Explore E5 + FAISS semantic, BM25 keyword, and hybrid retrieval",
    icon: Search,
  },
  {
    path: "/classification",
    label: "Document Classification",
    title: "Document Classification",
    subtitle: "TF-IDF + LinearSVC across 26 OpenAlex academic fields",
    icon: Tags,
  },
  {
    path: "/assistant",
    label: "Research Assistant",
    title: "Groq Research Assistant (RAG)",
    subtitle: "Grounded question answering with source document and page citations",
    icon: MessageSquareText,
  },
  {
    path: "/settings",
    label: "Settings",
    title: "Application Settings",
    subtitle: "Live backend configuration and authentication status",
    icon: Settings,
  },
];

export const CATEGORY_ICON = Layers;
export const BRAND_ICON = BookOpen;
