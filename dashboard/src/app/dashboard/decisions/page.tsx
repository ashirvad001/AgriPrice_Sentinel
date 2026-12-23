"use client";

import Link from "next/link";
import { MessageCircle } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { ArrowLeft, Calculator, FlaskConical, History, Landmark, SlidersHorizontal, Sprout } from "lucide-react";
import { useMarkets } from "@/lib/api";
import { identity, prettyDate, useWindows } from "@/lib/decisions";
import { QueryNotice, card, field, label, action } from "./controls";
import Simulator from "./simulator";
import MandiComparison from "./comparison";

const tabs = [
  { name: "Selling Simulator", icon: Calculator },
  { name: "Mandi Comparison", icon: Landmark },
  { name: "What-if Analysis", icon: SlidersHorizontal },
];

function LiveMarkets() {
  const query = useMarkets();
  const [id,setId] = useState("");
  if (query.isError || !query.data) return <QueryNotice failed={query.isError} retry={query.refetch}/>;
  const eligible = query.data.filter(m => m.source === "data.gov.in" && m.freshness !== "stale");
  const series = eligible.find(m => m.series_id === id) ?? eligible[0];
  if (!series) return <p role="status" className={card}>No fresh, verified live prices are available. Live rankings and selling advice are disabled.</p>;
  return <>
    <label className={label}><span>Verified reference market</span>
      <select className={field+" appearance-none"} value={series.series_id} onChange={e => setId(e.target.value)}>
        {eligible.map(m => <option key={m.series_id} value={m.series_id}>{[m.crop,m.mandi,m.state,m.district,m.variety,m.grade].join(" · ")}</option>)}
      </select></label>
    <MandiComparison key={series.series_id} series={series.series_id} origin="" live/>
  </>;
}

function HistoryTools({tab}:{tab:number}) {
  const search = useSearchParams();
  const [offset,setOffset] = useState(0);
  const query = useWindows(offset);
  const [id,setId] = useState(search.get("series_id") ?? "");
  const [selectedDay,setDay] = useState(search.get("origin") ?? "");
  if (query.isError || !query.data) return <QueryNotice failed={query.isError} retry={query.refetch}/>;
  const options = query.data.windows;
  const item = options.find(w => w.market.series_id === id) ?? options[0];
  const crop = item?.market.crop;
  const origin = item?.origins.includes(selectedDay) ? selectedDay : item?.origins[0];
  const match = item && id === item.market.series_id && (!selectedDay || selectedDay === origin);
  return <>
    <div className="flex items-center gap-3 rounded-xl border border-amber-500/25 bg-amber-400/[0.07] px-4 py-3 text-sm text-amber-100">
      <History className="shrink-0 text-amber-300" size={18}/>
      <span>Historical simulation — not current selling advice.</span>
    </div>
    {id && !match && <p role="status" className="text-sm text-amber-200">The requested series or date is unavailable here. Select a supported market and date below.</p>}
    {(offset > 0 || query.data.has_more) && <div className="flex gap-2">
      <button className={action} disabled={!offset} onClick={() => setOffset(offset-30)}>Previous markets</button>
      <button className={action} disabled={!query.data.has_more} onClick={() => setOffset(offset+30)}>More markets</button>
    </div>}
    {!item ? <p className={card}>No compatible observation windows. Load a historical archive with sufficient trading history.</p> :
      <>
        <section className={card+" grid items-end gap-3 sm:grid-cols-[1fr_2fr_1fr]"}>
          <label className={label}><span>Commodity</span>
            <select className={field+" appearance-none"} value={crop}
              onChange={e => setId(options.find(w => w.market.crop === e.target.value)!.market.series_id)}>
              {Array.from(new Set(options.map(w => w.market.crop))).map(c => <option key={c}>{c}</option>)}
            </select></label>
          <label className={label}><span>Mandi · district · state · variety · grade</span>
            <select className={field+" appearance-none"} value={item.market.series_id} onChange={e => setId(e.target.value)}>
              {options.filter(w => w.market.crop === crop).map(w =>
                <option key={w.market.series_id} value={w.market.series_id}>{identity(w.market)}</option>)}
            </select></label>
          <label className={label}><span>Forecast origin</span>
            <select className={field+" appearance-none"} value={origin} onChange={e => setDay(e.target.value)}>
              {item.origins.map(day => <option value={day} key={day}>{prettyDate(day)}</option>)}
            </select></label>
          <p className="text-xs text-slate-400 sm:col-span-3">{crop} · {identity(item.market)} · {item.market.source} · Archive</p>
        </section>
        {id && !match ? <button className={action} onClick={() => {setId(item.market.series_id);setDay(origin);}}>
          Use {item.market.mandi} on {prettyDate(origin)}</button> :
        <div key={item.market.series_id+origin+tab}>
          {tab === 1 ? <MandiComparison series={item.market.series_id} origin={origin} live={false}/> :
            <Simulator series={item.market.series_id} origin={origin} manual={tab === 2}/>}
        </div>}
      </>}
  </>;
}

export default function DecisionPage() {
  const [tab,setTab] = useState(0);
  const [live,setLive] = useState(false);
  return <main className="dark min-h-screen bg-slate-950 pb-16 text-slate-100 tabular-nums">
    <div className="border-b border-slate-800 bg-slate-900/60">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-4 sm:px-8">
        <Link href="/" className="flex items-center gap-2 text-sm font-semibold"><Sprout className="text-emerald-400" size={21}/>AgriPrice Sentinel</Link>
        <Link href="/dashboard/assistant" className="flex items-center gap-1 text-sm text-emerald-300"><MessageCircle size={16}/> AgriAI Copilot</Link>
        <Link href="/dashboard" className="flex items-center gap-1.5 text-sm text-slate-300 hover:text-emerald-300"><ArrowLeft size={16}/> Dashboard</Link>
      </div>
    </div>
    <div className="mx-auto max-w-7xl space-y-4 px-4 pt-6 sm:px-8 sm:pt-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div><h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Decision Assistant</h1>
          <p className="mt-1 text-sm text-slate-400">Compare net proceeds after storage, losses and selling costs.</p></div>
        <span className="flex items-center gap-1.5 rounded-full border border-slate-700 px-3 py-1.5 text-xs text-slate-300"><FlaskConical size={14}/> Analysis only</span>
      </div>
      <nav className="grid grid-cols-3 gap-1 rounded-xl border border-slate-800 bg-slate-900 p-1.5 sm:flex" aria-label="Decision tools">
        {tabs.map(({name,icon:Icon},i) => <button key={name} aria-pressed={tab === i} onClick={() => {setTab(i);setLive(false);}}
          className="flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-lg px-1 py-2.5 text-xs font-medium text-slate-300 hover:bg-slate-800 aria-pressed:bg-emerald-700 aria-pressed:text-white sm:flex-row sm:px-5 sm:text-sm">
          <Icon size={17}/>{name}</button>)}
      </nav>
      {tab === 1 && <div className="flex items-center justify-between gap-4 text-sm">
        <h2 className="font-medium">{live ? "Live observations" : "Historical comparison"}</h2>
        <button className={action} onClick={() => setLive(!live)}>{live ? "Use historical data" : "Check live markets"}</button>
      </div>}
      <Suspense fallback={<p>Loading decision tools…</p>}>
        {live ? <LiveMarkets/> : <HistoryTools tab={tab}/>}
      </Suspense>
    </div>
  </main>;
}
