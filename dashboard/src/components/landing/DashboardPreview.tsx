"use client";
import { MarketChoices, useMarketSelection } from "../CropMandiSelector";
import { useRouter } from "next/navigation";
import { marketLink, useMarketTime, usePriceHistory } from "@/lib/api";
import { MarketStatus } from "../MarketStatus";

export default function DashboardPreview() {
  const router = useRouter();
  const { query, selected, items, select } = useMarketSelection();
  const crop = selected?.crop ?? "";
  const mandi = selected?.mandi ?? "";
  const history = usePriceHistory(crop, mandi, 90, selected?.series_id, selected?.last_observation_date);
  const { historyIsStale } = useMarketTime();
  const rows = history.isError ? [] : history.data?.prices.flatMap(p =>
    p.modal_price == null ? [] : [{ name: p.date, price: p.modal_price }]
  ).slice(-6) ?? [];
  const maxPrice = Math.max(1, ...rows.map(r => r.price));

  return (
    <section id="dashboard-preview" className="py-20 md:py-28 bg-gradient-to-b from-white to-green-50 dark:from-slate-950 dark:to-slate-900 transition-colors duration-300">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">
        <div className="text-center max-w-2xl mx-auto mb-14">
          <span className="inline-block px-3 py-1 text-xs font-semibold bg-green-100 dark:bg-green-900/40 text-green-700 dark:text-green-400 rounded-full mb-4">Dashboard</span>
          <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 dark:text-white mb-4">Explore the Dashboard</h2>
          <p className="text-gray-600 dark:text-slate-400 text-lg">Select a reported crop and mandi to explore price history and check forecast availability.</p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Crop selector card */}
          <div className="bg-white dark:bg-slate-900 rounded-2xl border border-green-100 dark:border-slate-800 shadow-lg p-6 space-y-5">
            <h3 className="text-lg font-bold text-gray-900 dark:text-white">🌾 Select Crop & Market</h3>
            <div className="grid gap-3">
              <MarketStatus query={query} action="Market list" empty={!items.length ? "No markets with observed data." : undefined} />
              {selected && <MarketChoices selected={selected} items={items} onSelect={m => select(m.series_id)} />}
              <button
                disabled={!selected}
                onClick={() => selected && router.push(marketLink(selected))}
                className="w-full py-3 mt-2 text-sm font-bold text-white bg-green-600 rounded-xl hover:bg-green-700 shadow-lg shadow-green-200 dark:shadow-green-900/30 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
              >
                🚀 Open Dashboard
              </button>
            </div>
          </div>

          {/* Compare reports from the selected market */}
          <div className="bg-white dark:bg-slate-900 rounded-2xl border border-green-100 dark:border-slate-800 shadow-lg p-6">
            <h3 className="text-lg font-bold text-gray-900 dark:text-white mb-1">📊 Recent Price Comparison</h3>
            <p className="text-xs text-gray-500 dark:text-slate-500 mb-5">{crop && mandi ? `${crop} at ${mandi} (₹/qtl)` : "Select a crop and mandi to compare recent prices."}</p>
            <div className="space-y-3">
              {crop && mandi && <MarketStatus query={history} action="Price history"
                empty={rows.length ? undefined : "No historical data for this market."}
                stale={rows.length && historyIsStale(rows[rows.length - 1].name)
                  ? "Stale market data" : undefined} />}
              {rows.map((r, i) => (
                <div key={i} className="flex items-center gap-3">
                  <span className="w-20 text-sm font-medium text-gray-700 dark:text-slate-300 shrink-0">{r.name}</span>
                  <div className="flex-1 h-8 bg-gray-100 dark:bg-slate-800 rounded-lg overflow-hidden relative">
                    <div
                      className="h-full bg-gradient-to-r from-green-400 to-emerald-500 rounded-lg transition-all duration-700"
                      style={{ width: `${(r.price / maxPrice) * 100}%` }}
                    />
                    <span className="absolute right-2 top-1/2 -translate-y-1/2 text-xs font-semibold text-gray-700 dark:text-slate-300">₹{r.price.toLocaleString()}</span>
                  </div>

                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
