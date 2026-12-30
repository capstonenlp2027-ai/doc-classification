import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Bell, ChevronRight, Menu, Search, User } from "lucide-react";
import { APP_INFO, BRAND_ICON, NAV_ITEMS } from "../../utils/navigation";

export default function Topbar({ onOpenMobile }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [notifOpen, setNotifOpen] = useState(false);
  const notifRef = useRef(null);

  const currentItem =
    NAV_ITEMS.find((item) => item.path === location.pathname) || NAV_ITEMS[0];
  const BrandIcon = BRAND_ICON;

  // Close notifications dropdown on outside click
  useEffect(() => {
    const handleClick = (e) => {
      if (notifRef.current && !notifRef.current.contains(e.target)) {
        setNotifOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  // Ctrl+K / Cmd+K shortcut to jump straight to Semantic Search
  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        navigate("/search");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [navigate]);

  return (
    <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-slate-200/80 bg-white/95 px-4 backdrop-blur sm:px-6">
      {/* Left: mobile toggle + logo/breadcrumb */}
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobile}
          className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-700 lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-5 w-5" />
        </button>

        {/* Compact mobile brand */}
        <div className="flex items-center gap-2 lg:hidden">
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-brand-600 text-white">
            <BrandIcon className="h-3.5 w-3.5" />
          </div>
        </div>

        <div className="min-w-0">
          <div className="hidden items-center gap-1.5 text-[11px] font-medium text-slate-400 sm:flex">
            <Link to="/" className="transition hover:text-slate-700">
              {APP_INFO.name}
            </Link>
            <ChevronRight className="h-3 w-3" />
            <span className="text-slate-600">{currentItem.label}</span>
          </div>
          <h1 className="truncate text-sm font-semibold text-slate-900 sm:text-base">
            {currentItem.title}
          </h1>
        </div>
      </div>

      {/* Right: search shortcut + notifications + workspace label */}
      <div className="flex items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={() => navigate("/search")}
          className="hidden items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-500 transition hover:border-slate-300 hover:bg-white hover:text-slate-700 md:inline-flex"
        >
          <Search className="h-3.5 w-3.5" />
          <span>Search papers...</span>
          <kbd className="ml-2 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-400">
            Ctrl K
          </kbd>
        </button>

        {/* Notifications dropdown */}
        <div className="relative" ref={notifRef}>
          <button
            type="button"
            onClick={() => setNotifOpen((prev) => !prev)}
            className="relative rounded-lg p-2 text-slate-500 transition hover:bg-slate-100 hover:text-slate-700"
            aria-label="Notifications"
          >
            <Bell className="h-4 w-4" />
          </button>

          {notifOpen && (
            <div className="absolute right-0 mt-2 w-72 rounded-xl border border-slate-200 bg-white p-2 shadow-lg">
              <p className="px-2.5 py-1.5 text-xs font-semibold text-slate-900">
                Workspace Notices
              </p>
              <div className="px-2.5 py-4 text-center text-[11px] text-slate-500">
                No workspace notifications.
              </div>
            </div>
          )}
        </div>

        {/* Account indicator */}
        <button
          type="button"
          onClick={() => navigate("/settings")}
          className="flex items-center gap-2 rounded-lg border border-transparent py-1 pl-1 pr-2.5 transition hover:border-slate-200 hover:bg-slate-50"
          title="Workspace Settings"
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#0284C7] text-white">
            <User className="h-4 w-4" />
          </div>
          <div className="hidden text-left sm:block">
            <p className="text-xs font-semibold leading-none text-slate-800">
              Research Workspace
            </p>
          </div>
        </button>
      </div>
    </header>
  );
}
