"use client";

import { useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useMarketSelection } from "@/components/CropMandiSelector";
import { MarketStatus } from "@/components/MarketStatus";
import AlertForm from "@/components/AlertForm";
import { marketLink } from "@/lib/api";

export default function DashboardIndex() {
  const router = useRouter();
  const { selected, query } = useMarketSelection();
  useEffect(() => {
    if (selected) router.replace(marketLink(selected));
  }, [selected, router]);
  return (
    <main className="dark min-h-screen bg-slate-950 text-white p-6 space-y-6">
      <h1 className="text-xl font-bold">Market dashboard</h1>
      <Link href="/dashboard/assistant" className="mr-5 inline-block text-emerald-300">AgriAI Copilot</Link>
      <Link href="/dashboard/decisions" className="inline-block text-emerald-300">Decision Assistant</Link>
      <MarketStatus query={query} action="Market list"
        empty={!selected ? "No observed markets available." : undefined} />
      {!selected && <AlertForm />}
    </main>
  );
}
