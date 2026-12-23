import { useQuery } from "@tanstack/react-query";
import axios from "axios";
import { z } from "zod";
import { apiBase } from "./endpoints";

const decimal = z.string().refine(v => v.trim() !== "" && Number.isFinite(Number(v)));
const observation = z.object({
  series_id: z.string().regex(/^[a-f0-9]{64}$/), date: z.iso.date(),
  crop: z.string(), mandi: z.string(), district: z.string(), state: z.string(),
  grade: z.string(), variety: z.string(), unit: z.literal("INR/quintal"),
  source: z.enum(["agmarknet-parquet", "data.gov.in"]), modal_price: decimal,
  freshness: z.enum(["today", "recent", "stale"]),
});
const windowSchema = z.object({ market: observation, origins: z.array(z.iso.date()).min(1) });
const costs = z.object({
  transport_inr: decimal, loading_inr: decimal, unloading_inr: decimal, commission_pct: decimal, other_inr: decimal,
});
const sale = z.object({
  price_per_q: decimal, quantity_q: decimal, gross_inr: decimal, commission_inr: decimal,
  storage_inr: decimal, expenses_inr: decimal, net_inr: decimal, costs,
});
const reason = z.object({ code: z.string(), text: z.string() });
const simulation = z.object({
  status: z.string(), message: z.string(), inference_mode: z.enum(["historical_research", "hypothetical", "unavailable"]),
  model_version: z.string().nullable(), active_advice: z.literal(false), market: observation,
  target_date: z.iso.date(), billing_months: z.number(),
  estimate: z.object({
    now: sale, future: sale, difference_inr: decimal, change_pct: decimal.nullable(),
    break_even_per_q: decimal, higher_net: z.enum(["now", "future", "no_preference"]),
    reasons: z.array(reason), sensitivity: z.array(z.object({
      hypothetical_price: decimal, net_inr: decimal, difference_inr: decimal,
    })),
  }).nullable(),
  subsequent: z.object({ observed: observation, sale, difference_inr: decimal }).nullable(),
});
const ranking = z.object({
  mode: z.enum(["historical", "live"]), status: z.string(), message: z.string(), active_advice: z.literal(false),
  has_more: z.boolean(), rows: z.array(z.object({
    market: observation, reference: z.boolean(), rank: z.number().nullable(), reason,
    difference_inr: decimal.nullable(), sale: sale.nullable(),
  })),
});

export type Market = z.infer<typeof observation>;
export type Costs = z.infer<typeof costs>;
export type Result = z.infer<typeof simulation>;
export type Ranked = z.infer<typeof ranking>;
export type Draft = {
  quantity_q: string; horizon_days: number; storage_inr_per_q_month: string; storage_loss_pct: string;
  tolerance_inr: string; now: Costs; future: Costs;
};
export type Input = Draft & { series_id: string; origin: string; hypothetical_price?: string };
export type Comparison = {
  series_id: string; quantity_q: string; origin?: string; mode: "historical" | "live"; offset: number;
  quotes: { series_id: string; costs: Costs }[];
};
export const emptyCosts: Costs = {
  transport_inr: "0", loading_inr: "0", unloading_inr: "0", commission_pct: "0", other_inr: "0",
};
export const initial: Draft = {
  quantity_q: "20", horizon_days: 30, storage_inr_per_q_month: "0", storage_loss_pct: "0",
  tolerance_inr: "0", now: emptyCosts, future: emptyCosts,
};
const client = axios.create({ baseURL: apiBase + "/api/v1", timeout: 15000 });
const options = { staleTime: 0, gcTime: 0, retry: false, refetchOnWindowFocus: false };

export function useWindows(offset: number) {
  return useQuery({
    ...options, queryKey: ["decision-origins", offset],
    queryFn: async ({ signal }) => z.object({windows:z.array(windowSchema),has_more:z.boolean()}).parse(
      (await client.get("/decisions/origins", { signal, params: { offset } })).data),
  });
}

export function useSimulation(input: Input, valid: boolean) {
  const manual = input.hypothetical_price !== undefined;
  return useQuery({
    ...options, enabled: valid, queryKey: ["decision-scenario", input],
    queryFn: async ({ signal }) => {
      await new Promise(resolve => setTimeout(resolve, 220));
      const path = manual ? "/decisions/what-if" : "/decisions/simulate";
      const result = simulation.parse((await client.post(path, input, { signal })).data);
      if (result.market.series_id !== input.series_id || result.market.date !== input.origin ||
          (result.estimate && (manual
            ? result.inference_mode !== "hypothetical" || result.model_version || result.subsequent
            : result.inference_mode !== "historical_research" || !result.model_version))) {
        throw new Error("The response does not match this scenario.");
      }
      return result;
    },
  });
}

export function useRanking(input: Comparison, enabled: boolean) {
  return useQuery({
    ...options, enabled, queryKey: ["decision-comparison", input],
    queryFn: async ({ signal }) => {
      await new Promise(resolve => setTimeout(resolve, 200));
      const result = ranking.parse((await client.post("/markets/compare", input, { signal })).data);
      if (result.mode !== input.mode || result.rows.some(r =>
        (input.origin && r.market.date !== input.origin) || (r.reference && r.market.series_id !== input.series_id))) {
        throw new Error("Mismatched market response.");
      }
      return result;
    },
  });
}

export const rupees = (value: string | number) =>
  Number(value).toLocaleString("en-IN", { style: "currency", currency: "INR",
    minimumFractionDigits: Number.isInteger(Number(value)) ? 0 : 2, maximumFractionDigits: 2 });
export const signed = (value: string) => (Number(value) > 0 ? "+" : "") + rupees(value);
export const prettyDate = (v: string) => new Date(v).toLocaleDateString("en-IN",
  { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
export const identity = (m: Market) =>
  [m.mandi, m.district, m.state, m.variety || "Variety unspecified", m.grade || "Grade unspecified"].join(" · ");
