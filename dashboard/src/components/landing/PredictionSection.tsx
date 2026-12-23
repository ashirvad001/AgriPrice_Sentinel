"use client";
import { useState } from "react";
import { useForecast, useMarketTime, usePriceHistory } from "@/lib/api";
import { MarketStatus } from "../MarketStatus";
import DiscreteForecast from "../DiscreteForecast";
import ForecastChart from "../ForecastChart";
import { CROPS } from "@/lib/crops";

import { MarketChoices, useMarketSelection } from "../CropMandiSelector";

export default function PredictionSection() {
  const { query, selected, items, select } = useMarketSelection();
  const crop = selected?.crop ?? "";
  const location = selected?.mandi ?? "";
  const [horizon, setHorizon] = useState(30);
  const forecast = useForecast(crop, location, horizon, selected?.series_id);
  const history = usePriceHistory(crop, location, 90, selected?.series_id, selected?.last_observation_date);
  const result = forecast.isError ? undefined : forecast.data;
  const model = result && !("model_name" in result) ? result : undefined;
  const sparse = result && "model_name" in result ? result : undefined;
  const prices = history.isError ? undefined : history.data;
  const latest = prices?.prices.findLast(p => p.modal_price != null);
  const { forecastIsStale, historyIsStale } = useMarketTime();
  const stale = model && forecastIsStale(model.generated_at);

  return (
    <section id="predictions" className="py-20 md:py-28 bg-white dark:bg-slate-950 transition-colors duration-300">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">
        <div className="text-center max-w-2xl mx-auto mb-14">
          <span className="inline-block px-3 py-1 text-xs font-semibold bg-emerald-100 dark:bg-emerald-900/40 text-emerald-700 dark:text-emerald-400 rounded-full mb-4">🧠 ML Predictions</span>
          <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 dark:text-white mb-4">AI-Powered Price Forecasting</h2>
          <p className="text-gray-600 dark:text-slate-400 text-lg">Select a crop and market to check which forecasts are available.</p>
        </div>

        <div className="grid lg:grid-cols-5 gap-8">
          {/* Input panel */}
          <div className="lg:col-span-2 bg-gradient-to-br from-green-50 to-emerald-50 dark:from-slate-800 dark:to-slate-900 rounded-2xl border border-green-100 dark:border-slate-700 p-6 space-y-5">
            <h3 className="font-bold text-gray-900 dark:text-white text-lg">Try a Prediction</h3>
            <MarketStatus query={query} action="Market list" empty={!items.length ? "No markets with observed data." : undefined} />
            <div className="grid gap-3">
              {selected && <MarketChoices items={items} selected={selected} onSelect={m => select(m.series_id)} />}
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-slate-300 mb-1.5">Forecast Horizon</label>
              <div className="flex gap-2">
                {[30, 60, 90].map(h => (
                  <button key={h} onClick={() => setHorizon(h)} aria-pressed={horizon === h} className={`flex-1 py-2 rounded-lg text-xs font-semibold transition-all ${h === horizon ? "bg-green-600 text-white shadow-md" : "bg-white dark:bg-slate-700 border border-green-200 dark:border-slate-600 text-gray-600 dark:text-slate-300 hover:bg-green-50 dark:hover:bg-slate-600"}`}>{h} Days</button>
                ))}
              </div>
            </div>

            {/* Prediction result card */}
            <div className="bg-white dark:bg-slate-800 rounded-xl border border-green-200 dark:border-slate-600 p-4 space-y-2 shadow-sm">
              <MarketStatus query={forecast} action="Forecast" stale={stale ? "Stale forecast" : undefined} />
              {model && <>
                <p className="text-xs text-gray-500 dark:text-slate-400 uppercase">Predicted average ({horizon} days)</p>
                <p className="text-3xl font-extrabold text-green-700 dark:text-green-400">₹{model.avg_predicted_price.toLocaleString("en-IN")}/qtl</p>
                <p className="text-xs text-slate-500">Generated {new Date(model.generated_at).toLocaleString("en-IN")}</p>
              </>}
            </div>
          </div>
          <div className="lg:col-span-3 rounded-2xl bg-slate-900 p-4 text-slate-100 space-y-3">
            <MarketStatus query={history} action="Price history"
              empty={selected && !latest ? "No historical data for this market." : undefined}
              stale={latest && historyIsStale(latest.date)
                ? "Stale history. Last reported " + latest.date : undefined} />
            {sparse ? <DiscreteForecast result={sparse} history={prices} /> : (latest || model || history.isLoading || forecast.isLoading) &&
              <ForecastChart crop={CROPS.find(c => c.name === crop) ?? { name: crop, emoji: "🌿" }} forecast={model}
                history={prices} isLoading={!model && !latest} />}
          </div>
        </div>
      </div>
    </section>
  );
}
