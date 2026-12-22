"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { marketLink, useMarkets, type MarketSeries } from "@/lib/api";

export function useMarketSelection(preferred = "Wheat") {
  const query = useMarkets();
  const items = query.isError ? [] : query.data ?? [];
  const [id, select] = useState("");
  const selected = items.find(m => m.series_id === id) ??
    items.filter(m => m.crop.toLowerCase() === preferred.toLowerCase())
      .sort((a, b) => b.last_observation_date.localeCompare(a.last_observation_date))[0] ?? items[0];
  return { query, items, selected, select };
}

export function MarketChoices({ items, selected, onSelect }: {
  items: MarketSeries[]; selected?: MarketSeries; onSelect: (market: MarketSeries) => void;
}) {
  const crops = [...new Set(items.map(m => m.crop))];
  const current = items.filter(m => m.crop === selected?.crop);
  const style = "min-w-0 max-w-full rounded-lg border border-slate-500/50 px-3 py-2 text-sm bg-white text-slate-900 dark:bg-slate-800 dark:text-white";
  return (
    <>
      <select aria-label="Commodity" className={style} value={selected?.crop ?? ""}
        onChange={e => {
          const first = items.find(m => m.crop === e.target.value);
          if (first) onSelect(first);
        }}>
        {!selected && <option disabled value="">Select crop</option>}
        {crops.map(name => <option key={name}>{name}</option>)}
      </select>
      <select aria-label="Mandi and variety" className={style} value={selected?.series_id ?? ""}
        disabled={!selected} onChange={e => {
          const next = current.find(m => m.series_id === e.target.value);
          if (next) onSelect(next);
        }}>
        {!selected && <option value="">Select market</option>}
        {current.map(m => <option key={m.series_id} value={m.series_id}>
          {[m.mandi, m.district, m.state, m.variety, m.grade].filter(Boolean).join(" · ")}
        </option>)}
      </select>
    </>
  );
}

export default function CropMandiSelector({ currentCrop, currentMandi, seriesId }: {
  currentCrop: string; currentMandi: string; seriesId?: string;
}) {
  const router = useRouter();
  const query = useMarkets();
  const items = query.data ?? [];
  const matches = items.filter(m => m.crop.toLowerCase() === currentCrop.toLowerCase() &&
    m.mandi.toLowerCase() === currentMandi.toLowerCase() && (!seriesId || m.series_id === seriesId));
  const selected = matches.length === 1 ? matches[0] : undefined;
  return (
    <div className="flex flex-wrap items-center gap-2 max-w-full">
      {!selected && <span>{currentCrop} · {currentMandi}</span>}
      {!!items.length && <MarketChoices items={items} selected={selected}
        onSelect={market => router.push(marketLink(market))} />}
      {query.isError && <button onClick={() => void query.refetch()} className="text-sm underline">Retry market list</button>}
    </div>
  );
}
