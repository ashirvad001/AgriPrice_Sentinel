import { useState } from "react";
import { AskAgriAI } from "@/components/AskAgriAI";
import { ArrowRight, CalendarDays, ChevronDown, History, RotateCcw, Scale } from "lucide-react";
import { initial, prettyDate, rupees, signed, useSimulation, type Result, type Draft } from "@/lib/decisions";
import { NumberField, QueryNotice, action, card, costKeys, costNames, eyebrow, valid, validCosts } from "./controls";
import { SensitivityChart } from "./charts";

type Estimate = NonNullable<Result["estimate"]>;
type Sale = Estimate["now"];
const lines: [string, (s: Sale) => string][] = [
  ["Saleable quantity", s => Number(s.quantity_q).toLocaleString("en-IN", { maximumFractionDigits: 7 }) + " q"],
  ["Price per quintal", s => rupees(s.price_per_q)],
  ["Gross revenue", s => rupees(s.gross_inr)],
  ["Transport", s => rupees(s.costs.transport_inr)],
  ["Loading", s => rupees(s.costs.loading_inr)],
  ["Unloading", s => rupees(s.costs.unloading_inr)],
  ["Commission", s => rupees(s.commission_inr) + " (" + s.costs.commission_pct + "%)"],
  ["Other expenses", s => rupees(s.costs.other_inr)],
  ["Storage", s => rupees(s.storage_inr)],
  ["Total expenses", s => rupees(s.expenses_inr)],
  ["Net proceeds", s => rupees(s.net_inr)],
];

function Breakdown({ estimate }: { estimate: Estimate }) {
  return <details className={card}>
    <summary className="cursor-pointer font-semibold">Expense breakdown &amp; formulas</summary>
    <div className="mt-3 overflow-x-auto"><table className="w-full whitespace-nowrap text-right text-sm">
      <thead className="text-slate-400"><tr><th className="text-left">Lot calculation</th><th>At origin</th><th>Later</th></tr></thead>
      <tbody>{lines.map(([name, read]) => <tr key={name} className="border-t border-slate-800 last:text-emerald-300">
        <th scope="row" className="py-2 pr-4 text-left font-normal">{name}</th>
        <td className="pr-2">{read(estimate.now)}</td><td>{read(estimate.future)}</td></tr>)}</tbody>
    </table></div>
    <div className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
      <p>Gross = price × saleable quantity. Loss applies once to the stored lot. Storage = starting quantity × monthly rate × days ÷ 30.</p>
      <p>Net proceeds = gross − commission on gross − transport − loading − unloading − other costs − storage. Amounts round to paise, half up. Production and acquisition costs are excluded.</p>
      <p>Break-even is the lowest later price per quintal that matches or exceeds the origin net after rounding. Percentage change uses a positive origin net only.</p>
    </div>
  </details>;
}

function Results({ result, manual }: { result: Result; manual: boolean }) {
  const e = result.estimate;
  const actual = result.subsequent;
  if (!e) return <div role="status" className={card+" text-amber-200"}>{result.message}</div>;
  return <div className="min-w-0 space-y-4">
    <div className="grid gap-3 sm:grid-cols-2">
      {([e.now, e.future] as const).map((s, i) => <section key={i} className={card+(i ? " border-emerald-600/40 bg-emerald-950/35" : "")}>
        <h2 className={eyebrow}>{i ? manual ? "Hypothetical later net" : "Estimated later net" : "Net at origin"}</h2>
        <p className="my-2 text-3xl font-semibold tracking-tight" data-testid={i ? "later-net" : "origin-net"}>{rupees(s.net_inr)}</p>
        <p className="flex flex-wrap items-center gap-1.5 text-sm text-slate-300"><CalendarDays size={14}/>
          {prettyDate(i ? result.target_date : result.market.date)} · {rupees(s.price_per_q)}/q</p>
        <p className="mt-3 text-xs text-slate-400">{i ? manual ? "Your price assumption" : "Historical ML estimate · "+result.model_version
          : "Observed · "+result.market.source}</p>
      </section>)}
    </div>
    <section className={card} aria-live="polite">
      <div className="grid gap-4 border-b border-slate-700/70 pb-4 sm:grid-cols-2">
        <div><h2 className={eyebrow}>Additional proceeds</h2>
          <p className={"mt-1 text-2xl font-semibold "+(Number(e.difference_inr) < 0 ? "text-amber-200":"text-emerald-300")}
            data-testid="net-difference">{signed(e.difference_inr)} <span className="text-sm">{e.change_pct === null ? "No % basis" : "("+e.change_pct+"%)"}</span></p>
        </div>
        <div><h2 className={eyebrow}>Break-even price</h2>
          <p data-testid="break-even" className="mt-1 text-2xl font-semibold">{rupees(e.break_even_per_q)} <span className="text-sm font-normal text-slate-300">/ quintal</span></p>
        </div>
      </div>
      <h3 className="mt-4 flex items-center gap-2 font-semibold"><Scale className="text-emerald-300" size={18}/>
        {e.higher_net === "now" ? "Higher net at origin" : e.higher_net === "future" ? "Higher estimated net later" : "No clear preference"}</h3>
      <ul className="mt-2 space-y-1 text-sm leading-relaxed text-slate-300">
        {e.reasons.map(r => <li key={r.code}>{r.text}</li>)}
      </ul>
    </section>
    {manual ? <div className={card}><SensitivityChart estimate={e}/></div> :
      <section className={card+" border-sky-500/20 bg-sky-950/20"}>
        <h2 className="flex items-center gap-2 font-semibold text-sky-200"><History size={18}/> Subsequently observed outcome</h2>
        {actual ? <>
          <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-base font-semibold" data-testid="actual">
            <span>{rupees(actual.observed.modal_price)}/q on {prettyDate(actual.observed.date)}</span><ArrowRight size={16}/>
            <span>{rupees(actual.sale.net_inr)} net</span><span className="text-sm font-normal text-sky-200">{signed(actual.difference_inr)} vs origin</span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">Observed price from {actual.observed.source}. Net uses your assumed costs and loss. This outcome was excluded from the estimate.</p>
        </> : <p className="mt-2 text-sm text-slate-300">No matching observation on {prettyDate(result.target_date)}. No substitute price was used.</p>}
      </section>}
    <Breakdown estimate={e}/>
  </div>;
}

export default function Simulator({ series, origin, manual }: { series: string; origin: string; manual: boolean }) {
  const [draft, setDraft] = useState<Draft>(initial);
  const [price, setPrice] = useState("");
  const [saved, setSaved] = useState<{ price: string; draft: Draft; net: string }>();
  const ready = valid(draft.quantity_q,"quantity") && valid(draft.storage_loss_pct,"percent") &&
    valid(draft.storage_inr_per_q_month) && valid(draft.tolerance_inr) && validCosts(draft.now) && validCosts(draft.future);
  const priceReady = !manual || valid(price, "price");
  const query = useSimulation({ ...draft, series_id: series, origin, ...(manual ? { hypothetical_price: price } : {}) }, ready && priceReady);
  const result = !query.isError && ready && priceReady ? query.data : undefined;
  const reset = () => { setDraft(initial); setPrice(""); setSaved(undefined); };
  return <div className="grid items-start gap-4 xl:grid-cols-[390px_minmax(0,1fr)]">
    <section className={card+" space-y-4"}>
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">{manual ? "What-if assumptions" : "Sale assumptions"}</h2>
        <button className="flex items-center gap-1 text-xs font-medium text-emerald-300 hover:underline" onClick={reset}><RotateCcw size={13}/> Reset</button>
      </div>
      {result?.estimate && <AskAgriAI label={`${result.market.mandi} · ${origin} · ${draft.quantity_q} q with my expenses`}
        selection={{ ...draft, series_id: series, origin, ...(manual ? { hypothetical_price: price } : {}) }}
        question={manual ? "Explain my hypothetical selling scenario." : "Explain my historical selling simulation and break-even price."}/>}
      {manual && <div className="space-y-2">
        <NumberField name="Hypothetical future price (₹/q)" value={price} kind="price" onChange={setPrice}/>
        <p className="text-xs text-amber-200">Your input only. This view makes no ML prediction.</p>
      </div>}
      <div className="grid grid-cols-2 gap-3">
        <NumberField name="Quantity (quintals)" value={draft.quantity_q} kind="quantity" onChange={s => setDraft({...draft, quantity_q:s})}/>
        <NumberField name="Storage (₹/q/month)" value={draft.storage_inr_per_q_month} onChange={s => setDraft({...draft, storage_inr_per_q_month:s})}/>
      </div>
      <fieldset><legend className="mb-2 text-xs font-medium text-slate-300">Holding period</legend>
        <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-950 p-1">
          {[30,60,90].map(n => <button key={n} aria-pressed={draft.horizon_days === n}
            className="cursor-pointer rounded-md py-2 text-sm text-slate-300 aria-pressed:bg-emerald-700 aria-pressed:text-white"
            onClick={() => setDraft({...draft,horizon_days:n})}>{n} days</button>)}
        </div>
        <p className="mt-2 text-xs text-slate-400">30 days per billing month · Storage charged on the initial quantity.</p>
      </fieldset>
      <div className="grid grid-cols-2 gap-3">
        <NumberField name="Storage loss (%)" value={draft.storage_loss_pct} kind="percent" onChange={s => setDraft({...draft,storage_loss_pct:s})}/>
        <NumberField name="Tie tolerance (₹)" value={draft.tolerance_inr} onChange={s => setDraft({...draft,tolerance_inr:s})}/>
      </div>
      {manual && <input type="range" aria-label="Adjust storage loss" className="w-full accent-emerald-400" min="0" max="99.99" step="0.01" value={draft.storage_loss_pct || "0"}
        onChange={e => setDraft({...draft,storage_loss_pct:e.target.value})} />}
      <details className="group border-t border-slate-800 pt-4">
        <summary className="flex cursor-pointer list-none items-center justify-between font-medium"><span>Selling expenses</span><ChevronDown size={16} className="group-open:rotate-180"/></summary>
        <div className="mt-3 grid grid-cols-2 gap-3">
          {(["now","future"] as const).map(k => {
            const title = k === "now" ? "Origin" : "Future";
            return <fieldset key={k} className="min-w-0 space-y-2">
              <legend className="mb-1 text-sm text-emerald-300">{title} sale</legend>
              {costKeys.map(key => <NumberField key={key} prefix={title} name={costNames[key]} kind={key === "commission_pct" ? "percent" : "cost"}
                value={draft[k][key]} onChange={s => setDraft({...draft,[k]:{...draft[k],[key]:s}})}/>)}
            </fieldset>;
          })}
        </div>
        <button className={action+" mt-3"} onClick={() => setDraft({...draft,future:{...draft.now}})}>Copy origin expenses to future</button>
      </details>
      {result?.estimate && <p className="text-sm text-slate-300">Expenses including storage · {rupees(result.estimate.now.expenses_inr)} now / {rupees(result.estimate.future.expenses_inr)} later</p>}
      <p className="text-xs leading-relaxed text-slate-400">All costs start at zero. Enter totals for each sale separately. Commission applies to gross revenue. Results update automatically.</p>
      {manual && <>
        <button className={action} disabled={!result?.estimate} onClick={() => result?.estimate && setSaved({price,draft,net:result.estimate.future.net_inr})}>Save scenario for comparison</button>
        {saved && <div className="rounded-lg bg-slate-950 p-3 text-sm">Saved · {saved.draft.quantity_q} q · {saved.draft.horizon_days} days · {rupees(saved.price)}/q
          <p>Later net {rupees(saved.net)}</p>
          <button onClick={() => {setDraft(saved.draft);setPrice(saved.price);}} className="mt-2 text-emerald-300">Restore scenario</button></div>}
      </>}
    </section>
    {!ready || !priceReady ? <p role="status" className={card+" text-sm text-amber-200"}>
      {manual && !price ? "Enter a hypothetical price to see the net proceeds and sensitivity chart." :
        "Check the highlighted inputs. Use a positive quantity and price, nonnegative costs, and percentages below 100."}</p>
      : result ? <Results result={result} manual={manual}/> : <QueryNotice failed={query.isError} retry={query.refetch}/>}
  </div>;
}
