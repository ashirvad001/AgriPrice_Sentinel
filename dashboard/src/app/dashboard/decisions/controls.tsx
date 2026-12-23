import { AlertCircle, LoaderCircle } from "lucide-react";
import type { Costs } from "@/lib/decisions";

export const card = "rounded-2xl border border-slate-800 bg-slate-900/80 p-4 sm:p-5";
export const field = "block w-full min-w-0 rounded-lg border border-slate-600/80 bg-slate-950/75 px-3 py-2.5 text-sm font-medium text-slate-50 outline-none focus:border-emerald-400 focus:ring-2 focus:ring-emerald-400/30 aria-invalid:border-rose-400";
export const label = "block min-w-0 space-y-1.5 text-xs font-medium text-slate-300";
export const action = "inline-flex min-h-10 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm font-medium text-slate-100 hover:bg-slate-700 focus-visible:outline-emerald-400 disabled:opacity-50";
export const eyebrow = "text-[11px] font-semibold uppercase tracking-[0.13em] text-slate-400";
export const costNames: Record<keyof Costs, string> = {
  transport_inr: "Transport (₹)", loading_inr: "Loading (₹)", unloading_inr: "Unloading (₹)",
  commission_pct: "Commission (%)", other_inr: "Other costs (₹)",
};
export const costKeys = Object.keys(costNames) as (keyof Costs)[];

export function valid(value: string, kind = "cost") {
  const n = Number(value);
  const pattern = kind === "quantity" ? /^\d+(\.\d{1,3})?$/ : /^\d+(\.\d{1,2})?$/;
  return pattern.test(value) && (kind === "quantity" ? n > 0 && n <= 1000000 :
    kind === "percent" ? n < 100 : n <= 1e9 && (kind !== "price" || n > 0));
}
export const validCosts = (costs: Costs) => costKeys.every(k =>
  valid(costs[k], k === "commission_pct" ? "percent" : "cost"));

export function NumberField({ name, value, onChange, kind = "cost", prefix, optional = false }: {
  name: string; value: string; onChange: (s: string) => void; kind?: string; prefix?: string; optional?: boolean;
}) {
  return <label className={label}>
    <span>{name}</span>
    <input className={field} inputMode="decimal" autoComplete="off" value={value} placeholder={optional ? "Enter cost" : "Required"}
      aria-label={prefix ? prefix + " " + name : name}
      aria-invalid={!(optional && !value) && !valid(value, kind)}
      onChange={e => onChange(e.target.value)} />
  </label>;
}

export function QueryNotice({ failed, retry }: { failed: boolean; retry: () => void }) {
  return failed ? <div role="alert" className={card+" space-y-3 text-sm text-rose-200"}>
    <p className="flex items-center gap-2"><AlertCircle size={16}/> Unable to load results. Check the inputs and API connection.</p>
    <button onClick={retry} className={action}>Try again</button>
  </div> : <p role="status" className={card+" flex items-center gap-2 text-sm text-slate-300"}>
    <LoaderCircle size={16} className="animate-spin" /> Loading market data…</p>;
}
