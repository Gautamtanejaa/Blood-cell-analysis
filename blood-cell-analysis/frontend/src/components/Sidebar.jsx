import React from "react";
import { NavLink, useNavigate } from "react-router-dom";
import {
  LayoutDashboard,
  Upload,
  FlaskConical,
  MessageSquare,
  Microscope,
  LogOut,
  Moon,
  Sun,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

const navItems = [
  { to: "/dashboard", icon: LayoutDashboard, label: "Dashboard" },
  { to: "/upload",    icon: Upload,          label: "Image Upload" },
  { to: "/results",   icon: FlaskConical,    label: "Results" },
  { to: "/chat",      icon: MessageSquare,   label: "Chat" },
];

export default function Sidebar() {
  const { logout, user } = useAuth();
  const { isDark, toggleTheme } = useTheme();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <aside className="flex flex-col w-60 min-h-screen bg-white dark:bg-slate-900 border-r border-slate-200 dark:border-slate-700 shrink-0 animate-slide-in-left transition-colors duration-300">
      {/* Logo */}
      <div className="flex items-center gap-3 px-6 py-5 border-b border-slate-100 dark:border-slate-800 animate-fade-in">
        <div className="flex items-center justify-center w-9 h-9 rounded-xl bg-brand-600 dark:bg-brand-500 animate-pulse-slow">
          <Microscope className="w-5 h-5 text-white" />
        </div>
        <div>
          <p className="text-sm font-700 text-slate-900 dark:text-white leading-tight font-semibold">BloodCell</p>
          <p className="text-xs text-slate-400 dark:text-slate-500">Analysis Suite</p>
        </div>
      </div>

      {/* User info */}
      {user && (
        <div className="px-4 py-3 bg-gradient-to-r from-brand-50 to-accent-50 dark:from-brand-900/20 dark:to-accent-900/20 border-b border-slate-100 dark:border-slate-800 animate-fade-in">
          <p className="text-xs text-slate-500 dark:text-slate-400">Logged in as</p>
          <p className="text-sm font-semibold text-slate-900 dark:text-white truncate">{user.username}</p>
        </div>
      )}

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-1">
        {navItems.map(({ to, icon: Icon, label }, index) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 hover:scale-105 active:scale-95 animate-fade-in ${
                isActive
                  ? "bg-brand-50 dark:bg-brand-900/30 text-brand-700 dark:text-brand-400 shadow-sm"
                  : "text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-white"
              }`
            }
            style={{ animationDelay: `${index * 100}ms` }}
          >
            <Icon className="w-4.5 h-4.5 shrink-0" size={18} />
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Theme toggle */}
      <div className="px-3 pb-2">
        <button
          onClick={toggleTheme}
          className="flex items-center gap-3 w-full px-3 py-2.5 rounded-xl text-sm font-medium text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-800 transition-all duration-200 hover:scale-105 active:scale-95"
        >
          {isDark ? (
            <Sun className="w-4.5 h-4.5 shrink-0" size={18} />
          ) : (
            <Moon className="w-4.5 h-4.5 shrink-0" size={18} />
          )}
          {isDark ? "Light Mode" : "Dark Mode"}
        </button>
      </div>

      {/* Logout button */}
      <div className="px-3 pb-3">
        <button
          onClick={handleLogout}
          className="flex items-center gap-3 w-full px-3 py-2.5 rounded-xl text-sm font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-900/20 transition-all duration-200 hover:scale-105 active:scale-95"
        >
          <LogOut className="w-4.5 h-4.5 shrink-0" size={18} />
          Logout
        </button>
      </div>

      {/* Footer */}
      <div className="px-5 py-4 border-t border-slate-100 dark:border-slate-800 animate-fade-in">
        <p className="text-xs text-slate-400 dark:text-slate-500">
          AI-generated results are for research use only. Not for clinical diagnosis.
        </p>
      </div>
    </aside>
  );
}
