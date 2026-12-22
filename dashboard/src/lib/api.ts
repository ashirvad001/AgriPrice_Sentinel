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
const priceRecord = z.object({
  date, modal_price: z.number().nullable(), min_price: z.number().nullable(),
  max_price: z.number().nullable(), mandi: z.string().nullable(),
});
const priceHistory = z.object({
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
  if (status === 409) return "This record already exists.";
  return `${action} request failed (HTTP ${status}). Please try again.`;
}

function marketPath(crop: string, mandi: string) {
  return encodeURIComponent(crop) + "/" + encodeURIComponent(mandi);
}

// Surface network errors immediately, including when the browser is already offline.
const queryOptions = { staleTime: 60_000, retry: false, refetchOnWindowFocus: true, networkMode: "always" as const };

export function useForecast(crop: string, mandi: string, horizon: number) {
  return useQuery({
    ...queryOptions,
    queryKey: ["forecast", "model", crop, mandi, horizon],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/forecast/" + marketPath(crop, mandi), {
        params: { horizon }, signal,
      });
      return forecastResponse.refine(f => f.crop === crop && f.mandi === mandi &&
        f.horizon_days === horizon && f.forecast.length === horizon).parse(data);
    },
    enabled: !!crop && !!mandi,
  });
}

export function usePriceHistory(crop: string, mandi: string, days = 365) {
  return useQuery({
    ...queryOptions,
    queryKey: ["prices", "market", crop, mandi, days],
    queryFn: async ({ signal }) => {
      const { data } = await apiClient.get("/api/v1/prices/" + marketPath(crop, mandi), {
        params: { days }, signal,
      });
      return priceHistory.refine(h => h.crop === crop && h.mandi === mandi &&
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
