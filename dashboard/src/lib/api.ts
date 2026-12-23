import axios from "axios";
import { useEffect, useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import { z } from "zod";
import { apiBase } from "./endpoints";

const date = z.iso.date();
const timestamp = z.iso.datetime({ offset: true });
const forecastDay = z.object({
  date, predicted_price: z.number(), lower_bound: z.number(), upper_bound: z.number(),
});
const forecastResponse = z.object({
  crop: z.string(), mandi: z.string(), horizon_days: z.number().int().positive(),
  current_price: z.number().nullable(), msp: z.number().nullable(),
  avg_predicted_price: z.number(), recommendation: z.enum(["SELL", "HOLD"]),
  recommendation_reason: z.string(), forecast_source: z.literal("model"),
  forecast: z.array(forecastDay), generated_at: timestamp,
});
const marketSeries = z.object({
  series_id: z.string().regex(/^[a-f0-9]{64}$/), crop: z.string(), mandi: z.string(),
  district: z.string(), state: z.string(), variety: z.string(), grade: z.string(),
  unit: z.literal("INR/quintal"), source: z.string(), last_observation_date: date,
  freshness: z.enum(["today", "recent", "stale"]),
});
const probability = z.number().min(0).max(1);
const sparsePoint = z.object({
  horizon: z.union([z.literal(30), z.literal(60), z.literal(90)]),
  date, predicted_price: z.number().positive(), lower_bound: z.number().positive(),
  p50: z.number().positive(), upper_bound: z.number().positive(), change_pct: z.number(),
  quantiles_reordered: z.boolean(), actual_price: z.number().positive().nullable(),
  direction_probability: z.object({ decrease: probability, stable: probability, increase: probability }),
}).refine(p => p.lower_bound <= p.p50 && p.p50 <= p.upper_bound &&
  Math.abs(Object.values(p.direction_probability).reduce((a, b) => a + b, 0) - 1) < 0.00001);
const sparseForecast = marketSeries.extend({
  model_name: z.literal("XGBoost"), model_version: z.string().min(1), forecast_origin: date,
  inference_mode: z.enum(["live", "replay"]), current_price: z.number().positive(),
  generated_at: timestamp, interval: z.literal("P10-P90"), forecast_source: z.literal("model"),
  horizon_days: z.number().int(), forecast: z.array(sparsePoint).min(1).max(3),
}).refine(f => f.last_observation_date === f.forecast_origin &&
  f.forecast.length * 30 === f.horizon_days && f.forecast.every((p, i) =>
    p.horizon === (i + 1) * 30 && Date.parse(p.date) - Date.parse(f.forecast_origin) === p.horizon * DAY &&
    Math.abs((p.predicted_price / f.current_price - 1) * 100 - p.change_pct) < 0.01 &&
    (f.inference_mode === "replay" || (p.actual_price === null && f.freshness !== "stale"))));
export type SparseForecast = z.infer<typeof sparseForecast>;
export type MarketSeries = z.infer<typeof marketSeries>;
const priceRecord = z.object({
  source: z.string().nullish(),
  date, modal_price: z.number().positive().nullable(), min_price: z.number().positive().nullable(),
  max_price: z.number().positive().nullable(), mandi: z.string().nullable(),
}).refine(p => p.modal_price == null || (
  (p.min_price == null || p.min_price <= p.modal_price) &&
  (p.max_price == null || p.max_price >= p.modal_price)
));
const priceHistory = marketSeries.partial().extend({
  series_id: z.string().nullish(), district: z.string().nullish(), state: z.string().nullish(),
  variety: z.string().nullish(), grade: z.string().nullish(), source: z.string().nullish(),
  last_observation_date: date.nullish(), freshness: z.enum(["today", "recent", "stale", "unavailable"]).optional(),
  crop: z.string(), mandi: z.string(), days_requested: z.number().int(),
  total_records: z.number().int(), prices: z.array(priceRecord),
});
const shapFeature = z.object({
  feature_name: z.string(), shap_value: z.number(), farmer_label: z.string(), rank: z.number().int(),
});
const alertResponse = z.object({
  id: z.number().int().positive(), crop: z.string(), mandi: z.string(),
  threshold_price: z.number(), is_active: z.boolean(), created_at: z.iso.datetime({ offset: true, local: true }),
});

export type ForecastDay = z.infer<typeof forecastDay>;
export type ForecastResponse = z.infer<typeof forecastResponse>;
export type PriceRecord = z.infer<typeof priceRecord>;
export type PriceHistoryResponse = z.infer<typeof priceHistory>;
export type ShapFeature = z.infer<typeof shapFeature>;
type AlertCreate = Pick<z.infer<typeof alertResponse>, "crop" | "mandi" | "threshold_price">;
type Credentials = { phone: string; password: string };

const apiClient = axios.create({ baseURL: apiBase, timeout: 15000 });

const DAY = 86_400_000;

// Recheck age even on long-running displays, without requesting a fresh inference every minute.
export function useMarketTime() {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 60_000);
    return () => clearInterval(timer);
  }, []);
  return {
    now,
    historyIsStale: (date: string) => now - Date.parse(date) > 14 * DAY,
    forecastIsStale: (timestamp: string) => now - Date.parse(timestamp) > DAY,
  };
}

export function requestError(error: unknown, action: string): string {
  if (error instanceof z.ZodError) return `${action} failed. The API returned unexpected data.`;
  if (!axios.isAxiosError(error)) return `${action} failed. Please try again.`;
  if (!error.response) return "Backend unavailable. Check your connection and try again.";
  const { status, data } = error.response;
  if (action === "Forecast" && typeof data?.detail?.code === "string" &&
      typeof data.detail.message === "string") return data.detail.message;
  if (status === 503 && action === "Forecast") return "Forecast model unavailable for this market or horizon.";
  if (status === 401 || status === 403) {
    if (action === "Login") return "Incorrect phone number or password.";
    if (action === "Subscription") return "Please sign in again to save alerts.";
    return action + " requires authorization.";
  }
  if (status === 422) {
    const details = Array.isArray(data?.detail)
      ? data.detail.map((item: { msg?: string }) => item?.msg).filter(Boolean).join(" ") : "";
    return details || "Invalid request. Please check your selections.";
  }
  if (status === 409) return ["Price history", "Forecast"].includes(action)
    ? "Multiple markets or varieties match. Select a specific market above." : "This record already exists.";
  return `${action} request failed (HTTP ${status}). Please try again.`;
}

function marketPath(crop: string, mandi: string) {
  return encodeURIComponent(crop) + "/" + encodeURIComponent(mandi);
}

// Surface network errors immediately, including when the browser is already offline.
const queryOptions = { staleTime: 60_000, retry: false, refetchOnWindowFocus: true, networkMode: "always" as const };

export function useMarkets() {
  return useQuery({
    ...queryOptions,
    queryKey: ["observed-markets"],
    queryFn: async ({ signal }) => {
      const markets: MarketSeries[] = [];
      const ids = new Set<string>();
      for (let offset = 0; ; offset += 500) {
        const { data } = await apiClient.get("/api/v1/markets", { params: { limit: 500, offset }, signal });
        const page = z.array(marketSeries).max(500).parse(data);
        for (const item of page) {
          if (ids.has(item.series_id)) throw new Error("Repeated market page");
          ids.add(item.series_id);
          markets.push(item);
        }
        if (page.length < 500) return markets;
      }
    },
  });
}

export function marketLink(item: MarketSeries) {
  return "/dashboard/" + marketPath(item.crop, item.mandi) + "?series_id=" + item.series_id;
}

export function usePreparedReplays(enabled: boolean) {
  return useQuery({
    ...queryOptions,
    enabled,
    queryKey: ["prepared-replays"],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/forecast/replays", { signal });
      return z.array(marketSeries.pick({ crop: true, mandi: true, series_id: true })
        .extend({ forecast_origin: date })).max(100).parse(data);
    },
  });
}

export function useForecast(crop: string, mandi: string, horizon: number, seriesId?: string, origin?: string) {
  const mode = origin === undefined ? "live" : "replay";
  return useQuery({
    ...queryOptions,
    queryKey: ["forecast", "model", crop, mandi, horizon, seriesId, mode, origin],
    staleTime: 0, gcTime: 0,
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/forecast/" + marketPath(crop, mandi), {
        params: { horizon, series_id: seriesId, ...(mode === "replay" ? { mode, origin } : {}) }, signal,
      });
      if (mode === "replay" || data?.model_name === "XGBoost") {
        return sparseForecast.refine(f => f.crop === crop && f.mandi === mandi &&
          f.horizon_days === horizon && (!seriesId || seriesId === f.series_id) &&
          f.inference_mode === mode && (!origin || f.forecast_origin === origin)).parse(data);
      }
      return forecastResponse.refine(f => f.crop === crop && f.mandi === mandi &&
        f.horizon_days === horizon && f.forecast.length === horizon).parse(data);
    },
    enabled: !!crop && !!mandi && origin !== "",
  });
}

export function usePriceHistory(crop: string, mandi: string, days = 365, seriesId?: string, endDate?: string) {
  return useQuery({
    ...queryOptions,
    queryKey: ["prices", "market", crop, mandi, days, seriesId, endDate],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/prices/" + marketPath(crop, mandi), {
        params: { days, series_id: seriesId, end_date: endDate }, signal,
      });
      return priceHistory.refine(h => h.crop === crop && h.mandi === mandi &&
        (!seriesId || h.series_id === seriesId || (!h.series_id && !h.prices.length)) &&
        h.prices.every(p => !p.mandi || p.mandi.toLowerCase() === mandi.toLowerCase())).parse(data);
    },
    enabled: !!crop && !!mandi,
  });
}

export function useShapFeatures(crop: string) {
  return useQuery({
    ...queryOptions,
    queryKey: ["shap", "crop", crop],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/shap/" + encodeURIComponent(crop), { signal });
      return z.array(shapFeature).parse(data);
    },
    enabled: !!crop,
  });
}

export function useLogin() {
  return useMutation({
    networkMode: "always",
    mutationFn: async (credentials: Credentials) => {
      const { data } = await apiClient.post("/api/v1/auth/login", credentials);
      return z.object({
        access_token: z.string().min(1), token_type: z.string(), expires_in: z.number(),
      }).parse(data);
    },
  });
}

export function useRegister() {
  return useMutation({
    networkMode: "always",
    mutationFn: async (payload: Credentials & { full_name?: string }) => {
      const { data } = await apiClient.post("/api/v1/auth/register", payload);
      return z.object({
        id: z.number(), phone: z.string(), full_name: z.string().nullable(), created_at: z.string(),
      }).parse(data);
    },
  });
}

export function useSubscribeAlert() {
  return useMutation({
    networkMode: "always",
    retry: false,
    mutationFn: async ({ payload, token }: { payload: AlertCreate; token: string }) => {
      const result = await apiClient.post("/api/v1/alerts/subscribe", payload, {
        headers: { Authorization: "Bearer " + token },
      });
      return alertResponse.refine(a => result.status === 201 && a.is_active &&
        a.crop === payload.crop && a.mandi === payload.mandi &&
        a.threshold_price === payload.threshold_price).parse(result.data);
    },
  });
}
