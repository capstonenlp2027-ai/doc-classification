import { Link, NavLink } from "react-router-dom";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { APP_INFO, NAV_ITEMS } from "../../utils/navigation";

export default function Sidebar({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) {
  const navContent = (isCompact) => (
    <div className="flex h-full flex-col border-r border-slate-200 bg-white text-slate-600">
      {/* Brand header */}
      <div
        className={`flex h-16 shrink-0 items-center border-b border-slate-200/80 px-4 ${
          isCompact ? "justify-center" : "justify-between"
        }`}
      >
        <Link
          to="/"
          onClick={onCloseMobile}
          className="flex items-center gap-2.5 overflow-hidden transition hover:opacity-90"
          title="Back to QueryLeaf Home"
        >
          <img
            src="/images/queryleaf-logo.png"
            alt="QueryLeaf logo"
            className="h-8 w-8 shrink-0 object-contain"
          />
          {!isCompact && (
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold tracking-tight text-slate-900">
                {APP_INFO.name}
              </p>
              <p className="truncate text-[11px] text-slate-500">
                Research Platform
              </p>
            </div>
          )}
        </Link>

        {/* Mobile close button */}
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1 text-slate-500 hover:bg-sky-50 hover:text-sky-700 lg:hidden"
          aria-label="Close navigation menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Navigation items */}
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
        {!isCompact && (
          <p className="mb-2 px-2.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Workspace
          </p>
        )}
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/dashboard"}
              onClick={onCloseMobile}
              title={isCompact ? item.label : undefined}
              className={({ isActive }) =>
                `group flex items-center gap-3 rounded-lg px-2.5 py-2 text-sm transition-colors ${
                  isCompact ? "justify-center" : ""
                } ${
                  isActive
                    ? "bg-[#E0F2FE] font-medium text-[#0284C7]"
                    : "font-medium text-slate-600 hover:bg-sky-50 hover:text-sky-700"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <Icon
                    className={`h-4 w-4 shrink-0 ${
                      isActive ? "text-[#0284C7]" : "text-slate-400 group-hover:text-sky-700"
                    }`}
                  />
                  {!isCompact && <span className="truncate">{item.label}</span>}
                </>
              )}
            </NavLink>
          );
        })}
      </nav>

      {/* Workspace footer + collapse control */}
      <div className="border-t border-slate-200/80 p-3">
        {!isCompact && (
          <div className="mb-2.5 rounded-lg border border-sky-100 bg-[#F0F9FF] px-3 py-2 text-[11px] leading-snug text-slate-700">
            <p className="font-medium text-slate-800">QueryLeaf Workspace</p>
          </div>
        )}
        <button
          type="button"
          onClick={onToggleCollapse}
          className={`hidden w-full items-center gap-2 rounded-lg px-2.5 py-2 text-xs font-medium text-slate-500 transition hover:bg-sky-50 hover:text-sky-700 lg:flex ${
            isCompact ? "justify-center" : "justify-between"
          }`}
          aria-label={isCompact ? "Expand sidebar" : "Collapse sidebar"}
        >
          {!isCompact && <span>Collapse sidebar</span>}
          {isCompact ? (
            <ChevronRight className="h-4 w-4" />
          ) : (
            <ChevronLeft className="h-4 w-4" />
          )}
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop collapsible sidebar */}
      <aside
        className={`hidden shrink-0 transition-all duration-200 lg:block ${
          collapsed ? "w-[72px]" : "w-64"
        }`}
      >
        <div className="sticky top-0 h-screen">{navContent(collapsed)}</div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
        >
          <div
            className="fixed inset-0 bg-navy-900/50 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <aside className="relative z-50 h-full w-64 shadow-xl">
            {navContent(false)}
          </aside>
        </div>
      )}
    </>
  );
}
