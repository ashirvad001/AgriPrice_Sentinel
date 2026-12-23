"use client";

import { MessageCircle } from "lucide-react";
import { useRouter } from "next/navigation";
import type { Comparison, Input } from "@/lib/decisions";

type Market = { series_id: string; origin?: string; replay?: boolean; horizon_days?: number; mode?: "live" | "historical" };
export type Handoff = { question: string; label: string; selection: Market | Input | Comparison };

// Tab-local and single use. No expenses, model output or credentials in links or storage.
declare global {
  interface Window { agriDraft?: Handoff & { id: string; expires: number } }
}

export function takeDraft(): Handoff | undefined {
  const item = window.agriDraft;
  delete window.agriDraft;
  if (item && item.expires > Date.now() && new URLSearchParams(location.search).get("draft") === item.id)
    return item;
}

export function AskAgriAI({ selection, question, label }: Handoff) {
  const router = useRouter();
  return <button type="button" onClick={() => {
    const id = crypto.randomUUID();
    window.agriDraft = { selection, label, question, id, expires: Date.now() + 60000 };
    router.push("/dashboard/assistant?draft=" + id);
  }} className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 px-3 py-2 text-sm text-emerald-300 hover:bg-emerald-950">
    <MessageCircle size={16}/> Ask AgriAI
  </button>;
}
