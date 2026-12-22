"use client";

import { useEffect } from "react";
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
      <MarketStatus query={query} action="Market list"
        empty={!selected ? "No observed markets available." : undefined} />
      {!selected && <AlertForm />}
    </main>
  );
}
