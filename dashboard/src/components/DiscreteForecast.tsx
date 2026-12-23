"use client";

import { ComposedChart, CartesianGrid, Line, Scatter, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, ReferenceLine } from "recharts";
import type { SparseForecast, PriceHistoryResponse } from "@/lib/api";

const price = (n: number) => "₹" + n.toLocaleString("en-IN", { maximumFractionDigits: 2 });
const day = (n: number) => new Date(n).toISOString().slice(0, 10);

export default function DiscreteForecast({ result, history }: {
  result: SparseForecast; history?: PriceHistoryResponse;
}) {
  const points = [
    ...(history?.prices ?? []).filter(p => p.date <= result.forecast_origin && p.modal_price != null)
      .map(p => ({ time: Date.parse(p.date), observed: p.modal_price })),
    ...result.forecast.map(p => ({
      time: Date.parse(p.date), forecast: p.predicted_price, actual: p.actual_price,
      p10: p.lower_bound, p90: p.upper_bound,
    })),
  ];
  return <section className="rounded-2xl bg-slate-900 text-slate-100 border border-slate-700 p-4 space-y-4">
    <h2 className="font-semibold text-lg">{result.inference_mode === "replay" ? "Historical Replay" : "Live forecast"} · {result.crop} · {result.mandi}</h2>
    <p className="text-sm">Origin {result.forecast_origin} · {price(result.current_price)} per quintal · {result.freshness} · {result.source}</p>
    <div className="grid sm:grid-cols-3 gap-3">
      {result.forecast.map(p => <article key={p.horizon} className="rounded-xl bg-slate-800 p-4 space-y-2">
        <h3 className="text-sm text-slate-300">{p.horizon} days · {p.date}</h3>
        <p className="text-lg font-semibold text-emerald-300">{price(p.predicted_price)} <span className="text-sm">({p.change_pct > 0 ? "+" : ""}{p.change_pct.toFixed(2)}%)</span></p>
        <p className="text-sm">P10–P90 · {price(p.lower_bound)} – {price(p.upper_bound)}</p>
        {result.inference_mode === "replay" && <p className="text-sm text-amber-200">{p.actual_price == null
          ? "No reported actual" : "Actual " + price(p.actual_price) + " · Absolute error " + price(Math.abs(p.actual_price - p.predicted_price))}</p>}
      </article>)}
    </div>
    <p className="text-xs text-slate-300">Nominal 80% prediction intervals · INR per quintal · Changes from the origin price</p>
    <div className="h-80" aria-label="Observed prices and discrete forecast targets">
      <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 640, height: 320 }}>
        <ComposedChart data={points} margin={{ right: 24, left: 8, top: 10 }}>
          <CartesianGrid stroke="#334155" strokeDasharray="4 4" />
          <XAxis dataKey="time" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={day} minTickGap={35} fontSize={11} stroke="#cbd5e1" />
          <YAxis domain={["auto", "auto"]} tickFormatter={price} fontSize={11} stroke="#cbd5e1" />
          <Tooltip labelFormatter={value => day(Number(value))} contentStyle={{ backgroundColor: "#0f172a" }} />
          <Legend />
          <ReferenceLine x={Date.parse(result.forecast_origin)} stroke="#94a3b8" strokeDasharray="4 4" />
          <Line name="Observed" dataKey="observed" stroke="#60a5fa" dot={false} isAnimationActive={false} />
          <Scatter name="Forecast" dataKey="forecast" fill="#34d399" isAnimationActive={false} />
          <Scatter name="P10" dataKey="p10" shape="triangle" fill="#a78bfa" isAnimationActive={false} />
          <Scatter name="P90" dataKey="p90" shape="diamond" fill="#c4b5fd" isAnimationActive={false} />
          {result.inference_mode === "replay" && <Scatter name="Actual" dataKey="actual" shape="cross" fill="#fbbf24" isAnimationActive={false} />}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
    <p className="text-xs text-slate-400">{result.model_name} · {result.model_version} · Generated {result.generated_at}</p>
  </section>;
}
