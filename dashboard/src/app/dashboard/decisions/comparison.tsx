import { useState } from "react";
import { AskAgriAI } from "@/components/AskAgriAI";
import { ChevronLeft, ChevronRight, MapPin, X } from "lucide-react";
import { emptyCosts, identity, prettyDate, rupees, signed, useRanking, type Comparison, type Costs } from "@/lib/decisions";
import { PriceChart } from "./charts";
import { card, action, field, label, NumberField, valid, validCosts, costKeys, costNames, QueryNotice } from "./controls";

const blank = { ...emptyCosts, transport_inr: "" };

function MarketPage({ request, prev, next }: { request: Comparison; prev: () => void; next: () => void }) {
  const [selected, setSelected] = useState<string[]>([request.series_id]);
  const [expenses, setExpenses] = useState<Record<string, Costs>>({});
  const [quantity, setQuantity] = useState(request.quantity_q);
  const catalog = useRanking(request, true);
  const rows = catalog.data?.rows ?? [];
  const active = rows.filter(r => selected.includes(r.market.series_id));
  const quotes = active.flatMap(({market}) => {
    const costs = expenses[market.series_id];
    return costs && validCosts(costs) ? [{ series_id:market.series_id, costs }] : [];
  });
  const ready = valid(quantity,"quantity") && !active.some(r => {
    const c = expenses[r.market.series_id];
    return c && !validCosts({...c,transport_inr:c.transport_inr || "0"});
  });
  const result = useRanking({...request,quantity_q:quantity,quotes}, ready && !!rows.length && quotes.length > 0);
  if (catalog.isError || !catalog.data) return <QueryNotice failed={catalog.isError} retry={catalog.refetch}/>;
  if (!rows.length) return <p className={card} role="status">{catalog.data.message}</p>;
  const reference = rows.find(r => r.reference)!.market;
  const ranked = !result.isError && ready && quotes.length ? result.data : undefined;
  const shown = (ranked?.rows ?? rows).filter(r => selected.includes(r.market.series_id));
  const peers = rows.filter(r => !selected.includes(r.market.series_id));
  return <div className="space-y-4">
    <div className={card+" space-y-4"}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div><h2 className="font-semibold">Compare the same lot</h2>
          <p className="mt-1 text-xs text-slate-300">{reference.crop} · {reference.variety || "Unspecified variety"} · {reference.grade || "Unspecified grade"} · {prettyDate(reference.date)} · {reference.source} · {reference.freshness === "stale" ? "Stale for live use" : reference.freshness}</p>
        </div>
        <span className="flex items-center gap-2 text-sm text-sky-300"><MapPin size={15}/> Reference · {reference.mandi}</span>
        {ready && <AskAgriAI selection={{...request,quantity_q:quantity,quotes}}
          label={`${reference.mandi} · ${quantity} q · ${quotes.length} cost schedules`}
          question="Compare matching mandis for this lot using my entered costs."/>}
      </div>
      <div className="grid gap-3 sm:grid-cols-[180px_minmax(0,1fr)]">
        <NumberField name="Quantity (quintals)" value={quantity} onChange={setQuantity} kind="quantity"/>
        <label className={label}><span>Add a comparable mandi</span>
          <select value="" className={field+" appearance-none"} disabled={!peers.length}
            onChange={e => setSelected([...selected,e.target.value])}>
            <option value="" disabled>{peers.length ? "Select another mandi…" : "No additional matches on this page"}</option>
            {peers.map(({market:m}) => <option key={m.series_id} value={m.series_id}>{identity(m)}</option>)}
          </select></label>
      </div>
      {(catalog.data.has_more || request.offset > 0) && <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>Alternatives {request.offset + 1}–{request.offset+rows.length-1} · Changing page clears quotes.</span>
        <div className="flex gap-2"><button className={action} disabled={!request.offset} onClick={prev}><ChevronLeft size={14}/> Previous</button>
          <button className={action} disabled={!catalog.data.has_more} onClick={next}>Next <ChevronRight size={14}/></button></div>
      </div>}
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {active.map(({market:m, reference:home}) => {
          const id = m.series_id;
          const costs = expenses[id] ?? blank;
          function update(key: keyof Costs, value: string) { setExpenses({...expenses,[id]:{...costs,[key]:value}}); }
          return <article className="min-w-0 rounded-xl border border-slate-700/80 bg-slate-950/60 p-4" key={id}>
            <div className="flex items-center justify-between gap-2">
              <span className={"font-semibold "+(home ? "text-sky-300":"text-emerald-300")}>{m.mandi}</span>
              {!home && <button aria-label={"Remove "+m.mandi} onClick={() => setSelected(selected.filter(k => k !== id))}><X size={15}/></button>}
            </div>
            <p className="mb-3 text-xs text-slate-400">{m.district}, {m.state} · {rupees(m.modal_price)}/q</p>
            <div className="grid grid-cols-2 gap-2">
              {costKeys.filter(k => k === "transport_inr" || k === "commission_pct").map(k =>
                <NumberField key={k} name={costNames[k]} prefix={m.mandi} kind={k === "commission_pct" ? "percent" : "cost"}
                  optional={k === "transport_inr"} value={costs[k]} onChange={s => update(k,s)}/>)}
            </div>
            <details className="mt-3"><summary className="cursor-pointer text-xs text-slate-300">Loading, unloading &amp; other costs</summary>
              <div className="mt-2 grid grid-cols-2 gap-2">{costKeys.filter(k => k !== "transport_inr" && k !== "commission_pct").map(k =>
                <NumberField key={k} prefix={m.mandi} name={costNames[k]} value={costs[k]} onChange={s => update(k,s)}/>)}</div>
            </details>
          </article>;
        })}
      </div>
      <p className="text-xs text-slate-400">Transport is required for each lot, including the reference. Enter 0 for no charge. Other charges start at zero. No distances are assumed.</p>
    </div>
    {!ready ? <p role="alert" className={card}>Check the quantity and highlighted expenses.</p> :
      result.isError ? <QueryNotice failed retry={result.refetch}/> :
      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1.65fr)_minmax(0,1fr)]">
        <section className={card+" min-w-0"}>
          <h2 className="font-semibold">Net proceeds ranking</h2>
          <p role="status" className="mt-1 text-sm text-slate-300">{result.isFetching ? "Updating ranking…" :
            ranked?.status === "ranked" ? "Ranked by net proceeds after costs. Equal amounts share a rank." :
            ranked?.message ?? catalog.data.message}</p>
          <div className="mt-4 overflow-x-auto"><table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-400"><tr>{["Rank","Mandi","Modal / q","Expenses","Net","vs ref."].map(c =>
              <th className="whitespace-nowrap pb-3 pr-3 font-medium" key={c}>{c}</th>)}</tr></thead>
            <tbody>{shown.map(r => <tr key={r.market.series_id} className="border-t border-slate-800">
              <td className="pr-3 text-emerald-300">{r.rank ? "#"+r.rank : "—"}</td>
              <th scope="row" className="py-3 pr-4 font-medium">{r.market.mandi}<span className="block text-xs font-normal text-slate-400">{r.market.district}, {r.market.state}</span></th>
              <td className="pr-3">{rupees(r.market.modal_price)}</td>
              <td className="pr-3">{r.sale ? rupees(r.sale.expenses_inr) : "—"}</td>
              <td className="pr-3 font-semibold">{r.sale ? rupees(r.sale.net_inr) : "—"}</td>
              <td className="whitespace-nowrap">{r.reference ? "Ref." : r.difference_inr === null ? "—" : signed(r.difference_inr)}</td>
            </tr>)}</tbody>
          </table></div>
          <ul className="mt-2 space-y-1 text-xs leading-relaxed text-slate-300">{shown.map(r =>
            <li key={r.market.series_id}><strong>{r.market.mandi}</strong> · {r.reason.text}</li>)}</ul>
        </section>
        <div className={card}><PriceChart markets={shown.map(r => r.market)} reference={request.series_id}/></div>
      </div>}
  </div>;
}

export default function MandiComparison({series, origin, live}: {series:string; origin:string; live:boolean}) {
  const [offset,setOffset] = useState(0);
  const request: Comparison = {series_id:series, mode:live ? "live" : "historical", ...(live ? {} : {origin}),
    offset, quotes:[], quantity_q:"20"};
  return <MarketPage key={offset} request={request} prev={() => setOffset(offset-49)} next={() => setOffset(offset+49)}/>;
}
