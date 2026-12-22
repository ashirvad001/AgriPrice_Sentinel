import { useEffect, useState } from "react";
import { priceStreamUrl } from "./endpoints";

interface PriceUpdate {
  price: number;
  changePct: number;
  timestamp: string;
}

// This hook is mounted per crop/market. Stream messages never override model advice.
export function usePriceStream(crop: string, mandi: string) {
  const [update, setUpdate] = useState<PriceUpdate | null>(null);
  const [isConnected, setConnected] = useState(false);

  useEffect(() => {
    let closed = false;
    let retries = 0;
    let socket: WebSocket | undefined;
    let timer: ReturnType<typeof setTimeout>;

    function connect() {
      if (closed) return;
      try {
        socket = new WebSocket(priceStreamUrl(crop, mandi));
      } catch {
        return; // REST data stays available when the stream is unsupported.
      }
      socket.onopen = () => { if (!closed) setConnected(true); };
      socket.onmessage = ({ data }) => {
        if (closed) return;
        try {
          const row = JSON.parse(data);
          if (row.crop?.toLowerCase() !== crop.toLowerCase() ||
              row.mandi?.toLowerCase() !== mandi.toLowerCase()) return;
          // The initial frame is a cached forecast. Only use observed price frames.
          if (!Number.isFinite(row.modal_price) || row.modal_price <= 0 ||
              !Number.isFinite(Date.parse(row.timestamp))) return;
          retries = 0;
          setUpdate({ price: row.modal_price, timestamp: row.timestamp,
            changePct: Number.isFinite(row.change_pct) ? row.change_pct : 0 });
        } catch {
          // Ignore malformed frames.
        }
      };
      socket.onclose = () => {
        if (closed) return;
        setConnected(false);
        setUpdate(null);
        if (retries < 3) timer = setTimeout(connect, 2000 * 2 ** retries++);
      };
    }
    connect();
    return () => {
      closed = true;
      clearTimeout(timer);
      socket?.close();
    };
  }, [crop, mandi]);

  return { latestPrice: update?.price, changePct: update?.changePct ?? 0,
    timestamp: update?.timestamp, isConnected };
}
