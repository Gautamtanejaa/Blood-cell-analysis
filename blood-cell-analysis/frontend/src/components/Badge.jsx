import React from "react";

const variants = {
  blue:   "bg-brand-100 dark:bg-brand-900/30 text-brand-700 dark:text-brand-400",
  green:  "bg-emerald-100 dark:bg-emerald-900/30 text-emerald-700 dark:text-emerald-400",
  red:    "bg-red-100 dark:bg-red-900/30 text-red-700 dark:text-red-400",
  yellow: "bg-amber-100 dark:bg-amber-900/30 text-amber-700 dark:text-amber-400",
  gray:   "bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300",
};

export default function Badge({ label, variant = "blue" }) {
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium transition-colors duration-300 ${variants[variant]}`}>
      {label}
    </span>
  );
}
