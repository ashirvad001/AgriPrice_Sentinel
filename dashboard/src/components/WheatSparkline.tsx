"use client";
import { useMarkets, useMarketTime, usePriceHistory } from "@/lib/api";
import { MarketStatus } from "./MarketStatus";
import { TrendingUp, TrendingDown } from "lucide-react";
import { ResponsiveContainer, AreaChart, Area, Tooltip, YAxis } from "recharts";

interface PricePoint { date: string; price: number }

function SparkTooltip({ active, payload }: { active?: boolean; payload?: Array<{ value: number; payload: PricePoint }> }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="bg-white/95 dark:bg-slate-800/95 backdrop-blur shadow-lg rounded-lg px-3 py-2 border border-green-100 dark:border-slate-700 text-xs">
      <p className="text-gray-500 dark:text-slate-400">{d.date}</p>
      <p className="font-bold text-gray-800 dark:text-white">₹{d.price.toLocaleString("en-IN")}/qtl</p>
    </div>
  );
}

export default function WheatSparkline() {
  const markets = useMarkets();
  const wheat = markets.data?.filter(m => m.crop.toLowerCase() === "wheat")
    .sort((a,b) => b.last_observation_date.localeCompare(a.last_observation_date))[0];
  const query = usePriceHistory(wheat?.crop ?? "", wheat?.mandi ?? "", 90, wheat?.series_id, wheat?.last_observation_date);
  const { historyIsStale } = useMarketTime();
  const data = query.data?.prices.flatMap(p =>
    p.modal_price == null ? [] : [{ date: p.date, price: p.modal_price }]
  ) ?? [];
  if (query.isLoading || query.isError || !data.length) {
    return (
      <div className="min-h-64 flex flex-col justify-center px-4 gap-3 text-slate-600 dark:text-slate-300">
        <h3>Wheat price trend {wheat && "· " + wheat.mandi}</h3>
        <MarketStatus query={wheat ? query : markets} action="Price history" empty="No historical data for this market." />
      </div>
    );
  }
  const last = data[data.length - 1];
  const stale = historyIsStale(last.date);
  const lastPrice = data.length > 0 ? data[data.length - 1].price : null;
  const firstPrice = data.length > 1 ? data[0].price : null;
  const changePct =
    lastPrice != null && firstPrice != null && firstPrice !== 0
      ? ((lastPrice - firstPrice) / firstPrice) * 100
      : null;
  const isUp = (changePct ?? 0) >= 0;


  /* ── Live sparkline chart ────────────────────────────────────────────── */
  return (
    <div className="space-y-3">
      {/* Header row */}
      <div className="flex items-center justify-between px-1">
        <div>
          <p className="text-xs text-gray-400 dark:text-slate-500 uppercase tracking-wide">Wheat · {wheat?.mandi} · {last.date} {stale && "· Stale"}</p>
          <div className="flex items-center gap-2">
            <p className="text-xl font-bold text-gray-800 dark:text-white">
              ₹{lastPrice?.toLocaleString("en-IN")}
            </p>
            {changePct != null && (
              <span
                className={`inline-flex items-center gap-0.5 text-sm font-semibold ${
                  isUp ? "text-green-600" : "text-red-500"
                }`}
              >
                {isUp ? <TrendingUp className="w-4 h-4" /> : <TrendingDown className="w-4 h-4" />}
                {isUp ? "+" : ""}
                {changePct.toFixed(1)}%
              </span>
            )}
          </div>
        </div>
        <div className="flex gap-1">
          {["7D", "1M", "3M", "1Y"].map((t) => (
            <span
              key={t}
              className={`px-2 py-1 rounded text-xs font-medium ${
                t === "3M"
                  ? "bg-green-100 dark:bg-green-900/40 text-green-700 dark:text-green-400"
                  : "bg-gray-100 dark:bg-slate-700 text-gray-500 dark:text-slate-400"
              }`}
            >
              {t}
            </span>
          ))}
        </div>
      </div>

      {/* Recharts sparkline */}
      <div className="h-[200px]">
        <ResponsiveContainer width="100%" height="100%" minHeight={1}>
          <AreaChart data={data} margin={{ top: 4, right: 4, bottom: 4, left: 4 }}>
            <defs>
              <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#22c55e" stopOpacity={0.35} />
                <stop offset="100%" stopColor="#22c55e" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <YAxis domain={["dataMin - 50", "dataMax + 50"]} hide />
            <Tooltip
              content={<SparkTooltip />}
              cursor={{ stroke: "#16a34a", strokeWidth: 1, strokeDasharray: "4 4" }}
            />
            <Area
              type="monotone"
              dataKey="price"
              stroke="#16a34a"
              strokeWidth={2.5}
              fill="url(#sparkGrad)"
              dot={false}
              activeDot={{ r: 4, fill: "#16a34a", stroke: "#fff", strokeWidth: 2 }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
