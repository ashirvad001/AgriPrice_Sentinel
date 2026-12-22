// Public URLs are compiled into the browser bundle. Production defaults to the page origin.
const development = process.env.NODE_ENV === "development";
export const apiBase = (process.env.NEXT_PUBLIC_API_URL?.trim() ||
  (development ? "http://localhost:8000" : "")).replace(/\/+$/, "");

export function priceStreamUrl(crop: string, mandi: string, seriesId?: string) {
  const base = process.env.NEXT_PUBLIC_WS_URL?.trim() || apiBase || window.location.origin;
  const url = new URL(base, window.location.origin);
  if (url.protocol === "https:") url.protocol = "wss:";
  if (url.protocol === "http:") url.protocol = "ws:";
  if (!["ws:", "wss:"].includes(url.protocol)) throw new Error("Invalid WebSocket URL");
  url.pathname = url.pathname.replace(/\/+$/, "") +
    `/ws/prices/${encodeURIComponent(crop)}/${encodeURIComponent(mandi)}`;
  if (seriesId) url.searchParams.set("series_id", seriesId);
  return url.toString();
}
