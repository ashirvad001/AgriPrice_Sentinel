import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { rupees, type Result, type Market } from "@/lib/decisions";

const style = { backgroundColor: "#0f172a", borderColor: "#334155", color: "#f1f5f9", borderRadius: 10 };
const tick = { fill: "#cbd5e1", fontSize: 11 };
const format = (v: unknown) => rupees(Number(v));

export function SensitivityChart({ estimate }: { estimate: NonNullable<Result["estimate"]> }) {
  const data = estimate.sensitivity.map(p => ({ price: Number(p.hypothetical_price), net: Number(p.net_inr) }));
  const threshold = Number(estimate.break_even_per_q);
  if (data.length < 2) return <p>Insufficient distinct prices at paise precision.</p>;
  return <figure aria-label="Hypothetical price sensitivity" className="min-w-0 space-y-3">
    <figcaption className="font-semibold text-slate-50">How price changes net proceeds</figcaption>
    <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs">
      <span className="text-emerald-300">● Later net</span><span className="text-sky-300">– – Origin net</span>
      <span className="text-amber-200">Break-even {rupees(threshold)}/q</span></div>
    <div className="h-56">
      <ResponsiveContainer width="100%" height="100%" minWidth={0} initialDimension={{width:300,height:224}}>
        <LineChart data={data} margin={{ left: 2, right: 24, bottom: 2, top: 8 }}>
          <CartesianGrid vertical={false} stroke="#26364e" />
          <XAxis type="number" dataKey="price" domain={["dataMin","dataMax"]} tick={tick} tickFormatter={format} tickLine={false} />
          <YAxis width={80} tick={tick} tickFormatter={format} domain={["auto","auto"]} axisLine={false} tickLine={false} />
          <Tooltip contentStyle={style} formatter={format} labelFormatter={v => format(v)+"/q"} />
          <ReferenceLine y={Number(estimate.now.net_inr)} ifOverflow="extendDomain" stroke="#7dd3fc" strokeDasharray="5 4"/>
          <ReferenceLine x={threshold} stroke="#fcd34d" strokeDasharray="4 4"/>
          <Line name="Later net" type="linear" dataKey="net" stroke="#34d399" strokeWidth={3}
            dot={{ r: 3, fill: "#34d399" }} isAnimationActive={false}/>
        </LineChart>
      </ResponsiveContainer>
    </div>
    <p className="text-xs text-slate-400">Hypothetical prices per quintal from −20% to +20% of your entry. All costs and losses held fixed.</p>
  </figure>;
}

export function PriceChart({ markets, reference }: { markets: Market[]; reference: string }) {
  const data = markets.map(m => ({ name: m.mandi, price: Number(m.modal_price), id: m.series_id }));
  return <figure aria-label="Observed prices per quintal" className="min-w-0">
    <figcaption className="mb-3 font-semibold">Observed modal prices <span className="text-sm text-slate-400">· ₹/quintal</span></figcaption>
    <div style={{ height: Math.max(130, 42 * data.length + 30) }}>
      <ResponsiveContainer width="100%" height="100%" minWidth={0} initialDimension={{width:300,height:140}}>
        <BarChart layout="vertical" data={data} margin={{left: 0, right: 18, top: 0, bottom: 0}}>
          <CartesianGrid horizontal={false} stroke="#26364e" />
          <XAxis type="number" tick={tick} tickFormatter={format} tickLine={false} />
          <YAxis type="category" dataKey="name" width={100} tick={tick} interval={0} axisLine={false} tickLine={false}
            tickFormatter={v => String(v).length > 16 ? String(v).slice(0, 14)+"…" : String(v)} />
          <Tooltip formatter={format} cursor={{fill:"#1e293b"}} contentStyle={style} />
          <Bar dataKey="price" name="Modal price" barSize={16} radius={[0, 5, 5, 0]} isAnimationActive={false}>
            {data.map(m => <Cell key={m.id} fill={m.id === reference ? "#7dd3fc" : "#34d399"} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  </figure>;
}
