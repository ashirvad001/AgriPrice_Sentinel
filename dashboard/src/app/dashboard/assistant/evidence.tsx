import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Card } from "@/lib/copilot";

export function Evidence({ card }: {card: Card}) {
  return <article data-testid={"card-"+card.kind} className="mt-3 overflow-hidden rounded-2xl border border-slate-700 bg-slate-950/70 text-sm">
    <header className="border-b border-slate-800 px-4 py-3">
      <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
        <h3 className="font-semibold text-emerald-300">{card.title}</h3>
        <span className="text-xs text-amber-200">{card.inference_mode.replaceAll("_"," ")}</span>
      </div>
      <p>{card.identity}</p>
      {card.observed && <p className="mt-1 text-xs text-slate-400">{card.observed}{card.target && " → "+card.target} · {card.freshness}</p>}
    </header>
    <dl className="grid grid-cols-1 gap-px bg-slate-800 sm:grid-cols-2">
      {card.fields.map(({label,value}) => <div key={label} className="bg-slate-900 px-4 py-2">
        <dt className="text-xs text-slate-400">{label}</dt>
        <dd className="mt-1 font-medium tabular-nums text-white">{value}</dd>
      </div>)}
    </dl>
    {card.points.length > 0 && <div className="h-48 px-2 pt-4">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={card.points}>
          <XAxis dataKey="date" stroke="#94a3b8" fontSize={10} minTickGap={32} />
          <YAxis domain={["auto","auto"]} stroke="#94a3b8" fontSize={10} width={48}/>
          <Tooltip contentStyle={{ background:"#0f172a", borderColor:"#334155" }}/>
          <Area name="₹/q" dataKey="price" type="linear" dot={{r:1.5}} stroke="#34d399" fill="#065f46" isAnimationActive={false}/>
        </AreaChart>
      </ResponsiveContainer>
    </div>}
    {card.rows.length > 0 && <ul className="max-h-64 divide-y divide-slate-800 overflow-auto">
      {card.rows.map(({label,value},i) => <li key={i} className="flex flex-wrap justify-between gap-1 px-4 py-3">
        <span className="text-xs text-slate-300">{label}</span>
        <strong className="text-xs font-medium text-emerald-200">{value}</strong>
      </li>)}
    </ul>}
    <footer className="border-t border-slate-800 px-4 py-2 text-xs text-slate-400">
      {card.source}{card.model_version && " · "+card.model_version} · ₹/q = INR per quintal
    </footer>
  </article>;
}
