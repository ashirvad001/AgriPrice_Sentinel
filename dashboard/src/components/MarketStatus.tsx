import type { UseQueryResult } from "@tanstack/react-query";
import { requestError } from "@/lib/api";

type StatusProps = {
  query: Pick<UseQueryResult, "isFetching" | "error" | "refetch">;
  action: string;
  empty?: string;
  stale?: string;
};

export function MarketStatus({ query, action, empty, stale }: StatusProps) {
  const message = query.error ? requestError(query.error, action) : empty || stale;
  if (!message && !query.isFetching) return null;
  return (
    <div role={query.error ? "alert" : "status"}
      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-500/30 px-4 py-3 text-sm">
      <span>{query.isFetching ? `Loading ${action.toLowerCase()}…` : message}</span>
      {!query.isFetching && (
        <button type="button" className="font-semibold underline underline-offset-4"
          aria-label={`Retry ${action.toLowerCase()}`} onClick={() => void query.refetch()}>
          Retry
        </button>
      )}
    </div>
  );
}
