"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ArrowUp, ArrowUpRight, Check, Copy, LoaderCircle, MessagesSquare, RotateCcw, Sprout, Square, Trash2, X } from "lucide-react";
import { useAuth } from "@/lib/auth-context";
import { takeDraft, type Handoff } from "@/components/AskAgriAI";
import { availability, base, headers, problems, send, type Card, type Citation, type Query } from "@/lib/copilot";
import { CitedAnswer } from "./sources";
import { Evidence } from "./evidence";

const indicators = {
  verified: "Provider connectivity verified", disabled: "AI disabled",
  auth_failed: "Provider authentication failed", rate_limited: "Provider rate limit reached",
  unavailable: "Provider unavailable", unconfigured: "Provider unavailable · setup required",
};
const examples = [
  "Show available historical wheat markets.",
  "आगरा में गेहूं का भाव क्या था?",
  "Agra mandi mein gehun ka historical price batao.",
  "Explain the historical 30-day wheat forecast for Agra on 2025-04-01.",
  "Compare wheat mandis for 20 quintals in Agra on 2025-04-01.",
  "How do storage and transport affect break-even?",
];
const guides = [
  "How can a farmer register on eNAM?",
  "ई-नाम पर उपज की गुणवत्ता की जाँच कहाँ होती है?",
  "How was FIFO used in foodgrain storage?",
  "eNAM par trader seller ko payment kaise kar sakta hai?",
  "Which costs does CACP consider for MSP?",
  "PM Kisan app mein bina OTP ke e-KYC kaise hoti thi?",
];
type Turn = { query: Query; text: string; cards: Card[]; sources?: Citation[]; language?:string; error?: string };
const secondary = "inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-50";

function CopyAnswer({turn}: {turn:Turn}) {
  const [label,set] = useState("Copy");
  async function copy() {
    const facts = turn.cards.flatMap(c => [
      [c.title,c.identity,c.observed,c.target,c.source,c.freshness,c.inference_mode,c.model_version].filter(Boolean).join(" · "),
      ...[...c.fields,...c.rows].map(d => d.label+" — "+d.value),
    ]);
    const references = (turn.sources ?? []).map(({source,section},i) =>
      "["+(i+1)+"] "+[source.title,source.publisher,source.published ?? "Undated",section,source.url].join(" · "));
    try { await navigator.clipboard.writeText([turn.text,...facts,...references].join("\n")); set("Copied"); }
    catch { set("Copy failed"); }
  }
  return <button className={secondary} onClick={copy}>{label === "Copied" ? <Check size={14}/> : <Copy size={14}/>}{label}</button>;
}

export default function AssistantPage() {
  const { token, isLoading, user } = useAuth();
  if (isLoading) return <main className="min-h-dvh bg-slate-950 p-8 text-white">Loading AgriAI…</main>;
  return <Conversation key={user?.phone ?? "guest"} token={user ? token : null}/>;
}

function Conversation({token}: {token:string|null}) {
  const status = useQuery({
    queryKey:["assistant-status"], retry:false, staleTime:0, refetchInterval:30000,
    queryFn:async ({signal}) => {
      const r = await fetch(base+"/status",{signal,cache:"no-store"});
      if (!r.ok) throw new Error();
      return availability.parse(await r.json());
    },
  });
  const available = status.data?.available && !status.isError;
  const state = status.isError ? "unavailable" : status.data?.status;
  const indicator = !state ? "Checking provider" : state === "configured"
    ? status.data?.provider+" configured · connectivity unverified" : indicators[state];
  const [draft,setDraft] = useState<Handoff>();
  const [input,setInput] = useState("");
  const [language,setLanguage] = useState("auto");
  const [session,setSession] = useState<string>();
  const [turns,setTurns] = useState<Turn[]>([]);
  const [busy,setBusy] = useState(false);
  const [activity,setActivity] = useState("");
  const [notice,setNotice] = useState("");
  const controller = useRef<AbortController | null>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const editor = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const item = takeDraft();
    if (item) {
      queueMicrotask(() => { setDraft(item); setInput(item.question); });
    }
    return () => controller.current?.abort();
  },[]);
  useEffect(() => {
    const view = scroll.current;
    if (view) view.scrollTop = view.scrollHeight;
  },[turns,activity]);
  const ready = !!token && available && !busy;
  async function submit(retry?: Query) {
    if (!ready || !token || controller.current || (!retry && !input.trim())) return;
    const query = retry ?? { message:input.trim(), language, conversation_id:session, selection:draft?.selection };
    const previous = (retry ? turns.slice(0,-1) : turns).slice(-23);
    const current = new AbortController();
    controller.current = current;
    setBusy(true); setNotice(""); setActivity("Connecting"); setInput(""); setDraft(undefined);
    setTurns([...previous,{query,text:"",cards:[]}]);
    try {
      const id = await send(query,token,AbortSignal.any([current.signal,AbortSignal.timeout(130000)]),
        (progress,text,cards,sources,language) => {
          setActivity(progress);
          setTurns([...previous,{query,text,cards,sources,language}]);
        });
      setSession(id);
    } catch (e) {
      const code = current.signal.aborted ? "cancelled" : e instanceof Error ? e.message : "";
      const error = Object.hasOwn(problems,code) ? problems[code] : "Couldn’t complete the response. Try again.";
      setTurns([...previous,{query,text:"",cards:[],error}]);
    } finally {
      controller.current = null;
      setActivity(""); setBusy(false);
      // Read the API process's last observed connectivity. This endpoint never calls the model.
      if (!current.signal.aborted) void status.refetch();
    }
  }
  async function clear() {
    if (session && token) {
      setBusy(true);
      try {
        const response = await fetch(base+"/conversations/"+session,{method:"DELETE",headers:headers(token),signal:AbortSignal.timeout(8000)});
        if (!response.ok && response.status !== 404) throw new Error();
      } catch {
        setNotice("Couldn’t clear server memory. Please retry."); return;
      } finally { setBusy(false); }
    }
    setNotice(""); setSession(undefined); setTurns([]); setInput(""); setDraft(undefined);
  }
  return <main className="dark flex h-dvh flex-col overflow-hidden bg-slate-950 text-slate-100">
    <header className="border-b border-slate-800 bg-slate-900/60">
      <nav className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-7">
        <Link href="/dashboard" className="flex items-center gap-2 text-sm text-slate-300"><ArrowLeft size={16}/> Dashboard</Link>
        <Link href="/dashboard/decisions" className="text-sm text-emerald-300">Decision Assistant</Link>
      </nav>
    </header>
    <div className="mx-auto flex min-h-0 w-full max-w-4xl flex-1 flex-col px-3 sm:px-7">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 py-3 sm:py-5">
        <div className="flex items-center gap-2.5">
          <span className="rounded-xl bg-emerald-400/10 p-2 text-emerald-300"><Sprout size={23}/></span>
          <div><h1 className="text-lg font-semibold tracking-tight">AgriAI Copilot</h1>
            <div role="status" className="flex items-center gap-1.5 text-xs text-slate-400">
              <span className={"size-1.5 rounded-full "+(state === "verified"?"bg-emerald-400":"bg-amber-300")}/>
              <span data-testid="provider-state">{indicator}</span>
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <select aria-label="Response language" className="rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs"
            value={language} onChange={e => setLanguage(e.target.value)}>
            <option value="auto">Auto</option><option value="en">English</option>
            <option value="hi">हिन्दी</option><option value="hinglish">Hinglish</option>
          </select>
          <button className={secondary} aria-label="Clear conversation" disabled={busy} onClick={clear}><Trash2 size={15}/> Clear</button>
        </div>
      </div>
      <div ref={scroll} className="min-h-0 flex-1 overflow-y-auto py-4 pr-1 [overflow-wrap:anywhere]" aria-label="Conversation">
        {!turns.length && <div className="mx-auto max-w-2xl py-2 sm:py-9">
          <MessagesSquare size={28} className="mb-4 text-emerald-300"/>
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">Explore your mandi data</h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">Check reported prices, revisit a forecast or work out what a sale would have earned after expenses.</p>
          <div className="mt-6 grid gap-2 sm:grid-cols-2">
            {examples.map(q => <button key={q} disabled={busy} onClick={() => {setInput(q);setDraft(undefined);editor.current?.focus();}}
              className="flex items-start justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-left text-sm leading-relaxed text-slate-200 hover:border-emerald-600">
              {q}<ArrowUpRight className="mt-1 shrink-0 text-emerald-400" size={15}/>
            </button>)}
          </div>
          {status.data?.documents && <div className="mt-6 border-t border-slate-800 pt-4">
            <h3 className="font-semibold text-emerald-300">Explore official guidance</h3>
            <p className="mt-1 mb-3 text-xs text-slate-400">Answers cite archived eNAM and government publications.</p>
            <div className="grid gap-x-5 sm:grid-cols-2">
              {guides.map(q => <button key={q} disabled={busy}
                onClick={() => {setInput(q);setDraft(undefined);editor.current?.focus();}}
                className="flex justify-between gap-3 border-b border-slate-800 py-3 text-left text-sm text-slate-200 hover:text-emerald-300">
                {q}<ArrowUpRight size={15} className="mt-1 shrink-0 text-emerald-400"/>
              </button>)}
            </div>
          </div>}
        </div>}
        {turns.map((turn,i) => <section key={i} className="mb-5 space-y-3">
          <p className="ml-auto w-fit max-w-[90%] whitespace-pre-wrap rounded-2xl rounded-tr-sm bg-emerald-900 px-4 py-3 text-sm leading-relaxed">{turn.query.message}</p>
          {(turn.text || turn.error) && <div className="mr-auto max-w-3xl rounded-2xl rounded-tl-sm bg-slate-900 p-4 text-sm leading-relaxed">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-emerald-300"><Sprout size={15}/> AgriAI</div>
            {turn.error ? <div role="alert" className="text-amber-200">{turn.error}
              {i === turns.length-1 && <button className={secondary} disabled={!ready} onClick={() => submit(turn.query)}><RotateCcw size={13}/> Retry</button>}
            </div> : <>
              <CitedAnswer text={turn.text} sources={turn.sources ?? []} language={turn.language ?? "en"}/>
              {turn.cards.map((c,j) => <Evidence key={j} card={c}/>)}
              {(!busy || i !== turns.length-1) && <CopyAnswer turn={turn}/>}
            </>}
          </div>}
        </section>)}
        {busy && activity && <div role="status" className="flex items-center gap-2 text-sm text-emerald-300"><LoaderCircle size={16} className="animate-spin"/>Generating response · {activity}…</div>}
      </div>
      <footer className="py-3">
        {notice && <p role="alert" className="mb-2 text-sm text-amber-200">{notice}</p>}
        {!status.isPending && (!available || !token) && <div className="mb-3 rounded-xl border border-amber-400/20 bg-amber-400/5 px-3 py-2 text-sm text-amber-100">
          {!available ? <>Chat is unavailable. Market and decision tools remain independent. <button className="underline" onClick={() => status.refetch()}>Check again</button></>
            : <Link href="/login" className="underline">Sign in to use AgriAI Copilot</Link>}
        </div>}
        {draft && <button className={secondary+" mb-1"} onClick={() => setDraft(undefined)}>{draft.label}<X size={14}/></button>}
        <div className="flex items-end gap-2 rounded-2xl border border-slate-700 bg-slate-900 p-2 focus-within:border-emerald-500">
          <textarea aria-label="Message AgriAI" rows={2} maxLength={2000} value={input} disabled={busy}
            onChange={e => setInput(e.target.value)} placeholder={status.data?.documents ? "Ask about markets, costs or official guidance…" : "Ask about a crop, mandi or expense…"}
            onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {e.preventDefault(); void submit();} }}
            className="min-w-0 flex-1 resize-none bg-transparent p-2 text-sm outline-none"/>
          {busy ? <button aria-label="Stop generation" onClick={() => controller.current?.abort()} className="rounded-xl bg-slate-700 p-3"><Square size={16}/></button>
            : <button aria-label="Send" disabled={!ready || !input.trim()} onClick={() => submit()} className="rounded-xl bg-emerald-400 p-3 text-slate-950 disabled:opacity-40"><ArrowUp size={18}/></button>}
        </div>
        <p className="mt-2 text-center text-[11px] text-slate-400">Questions and selected results go to the configured provider. Keep personal details private. Historical analysis only.</p>
      </footer>
    </div>
  </main>;
}
