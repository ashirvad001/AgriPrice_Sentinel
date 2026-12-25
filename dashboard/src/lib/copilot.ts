import { z } from "zod";
import { apiBase } from "./endpoints";
import type { Handoff } from "@/components/AskAgriAI";

export const base = apiBase + "/api/v1/assistant";
export const availability = z.object({
  status: z.enum(["configured", "disabled", "unconfigured", "verified", "auth_failed", "rate_limited", "unavailable"]),
  provider: z.string().nullable(), available: z.boolean(), documents:z.boolean().optional(),
});
const citation = z.object({
  passage_id:z.string(), section:z.string(), page:z.number().int().positive().nullable(),
  excerpt:z.string().max(330), source:z.object({
    title:z.string(), publisher:z.string(), published:z.iso.date().nullable(),
    url:z.url().refine(value => {
      const url = new URL(value);
      return url.protocol === "https:" && !url.username && !url.password && !url.port &&
        /\.(gov|nic)\.in$/.test(url.hostname);
    }),
  }),
});
export type Citation = z.infer<typeof citation>;
const datum = z.object({ label: z.string(), value: z.string() });
const card = z.object({
  kind: z.enum(["price","history","forecast","comparison","simulation","break_even","catalog"]),
  title: z.string(), identity: z.string(), source: z.string(), observed: z.iso.date().nullable(),
  freshness: z.string().nullable(), inference_mode: z.string(), model_version: z.string().nullable(),
  target: z.iso.date().nullable(), fields: z.array(datum), rows: z.array(datum),
  points: z.array(z.object({date:z.iso.date(), price:z.number().positive()})),
});
export type Card = z.infer<typeof card>;
export type Query = { message: string; language: string; conversation_id?: string; selection?: Handoff["selection"] };
const labels: Record<string,string> = {
  lookup_catalog:"Looking up markets", get_market_price:"Checking observations",
  get_price_history:"Reading price history", get_price_forecast:"Verifying the historical forecast",
  compare_mandis:"Comparing mandis", simulate_selling_options:"Calculating proceeds",
  calculate_break_even_price:"Calculating break-even",
  search_agricultural_knowledge:"Searching agricultural documents",
  checking_sources:"Checking relevant sources", preparing_answer:"Preparing the answer",
};
export const problems: Record<string,string> = {
  unavailable:"The AI provider is unavailable.", timeout:"The request timed out.",
  rate_limited:"Message limit reached. Wait a minute before retrying.",
  provider_limited:"The provider rate limit was reached. Try again later.",
  provider_auth:"Provider authentication failed. The backend key needs attention.",
  provider_access:"Provider access denied. Check account permissions.",
  provider_quota:"The provider quota is exhausted.",
  provider_model:"The configured model is unavailable.",
  provider_failed:"Provider unavailable. Please retry later.",
  provider_schema:"The provider rejected the tool definitions.",
  provider_function:"I couldn’t verify the tool request. Your saved inputs are unchanged. Try one change at a time and include units for costs.",
  provider_structured:"The response format was unsupported.",
  provider_invalid:"The provider response could not be verified.",
  provider_incomplete:"The provider stopped before finishing the response.",
  invalid_date:"Please check the calendar date.",
  private_input:"Remove personal information and credentials before sending.",
  session_expired:"This conversation expired. Clear it to start again.",
  session_busy:"The previous request is still ending. Retry shortly.",
  invalid_request:"Check the message and selected parameters.",
  tool_denied:"An unsupported tool request was blocked.", tool_limit:"The tool limit was reached.",
  auth:"Please sign in again.", cancelled:"Generation stopped.",
};
export function headers(token:string) {
  return {"Content-Type":"application/json", Authorization:"Bearer "+token};
}

export async function send(query: Query, token: string, signal: AbortSignal,
    show: (activity: string, text: string, cards: Card[], sources: Citation[], language:string) => void) {
  const response = await fetch(base+"/chat/stream",{
    method:"POST", signal, headers:headers(token), body: JSON.stringify(query), cache:"no-store",
  });
  if (response.status === 401) throw new Error("auth");
  if (!response.ok) throw new Error((await response.json()).detail);
  if (!response.body) throw new Error("incomplete");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", text = "", activity = "Understanding your question", started = "", language = "en";
  const cards: Card[] = [];
  const sources: Citation[] = [];
  try {
    for (;;) {
      const {value,done} = await reader.read();
      if (done) throw new Error("incomplete");
      buffer = (buffer + value).replaceAll("\r\n", "\n");
      let split;
      while ((split = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0,split);
        buffer = buffer.slice(split+2);
        if (block.startsWith(":")) continue;
        const [event,line] = block.split("\n");
        const data = JSON.parse(line.slice(6));
        switch (event.slice(7)) {
          case "response_started":
            started = z.uuid().parse(data.conversation_id);
            language = z.enum(["en","hi","hinglish"]).parse(data.language);
            break;
          case "activity": activity = labels[data.stage] || "Checking data"; break;
          case "tool_started": activity = labels[data.tool] || "Checking data"; break;
          case "tool_completed": activity = "Validating the answer"; break;
          case "text_delta": activity = ""; text += z.string().parse(data.text); break;
          case "structured_result":
            if (data.card) cards.push(card.parse(data.card));
            if (data.tool === "search_agricultural_knowledge") {
              for (const claim of z.array(z.object({citation})).max(2).parse(data.claims)) {
                sources.push(claim.citation);
              }
            }
            break;
          case "error": throw new Error(data.code);
          case "response_completed":
            if (started && started === data.conversation_id && data.active_advice === false && text)
              return started;
            throw new Error("incomplete");
        }
        show(activity,text,[...cards],[...sources],language);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}
