import { useId, useRef } from "react";
import { ArrowUpRight, BookOpen, ChevronDown } from "lucide-react";
import type { Citation } from "@/lib/copilot";

export function CitedAnswer({text,sources,language}:{text:string;sources:Citation[];language:string}) {
  const prefix = useId();
  const panels = useRef<(HTMLDetailsElement | null)[]>([]);
  const hi = language === "hi";
  const mixed = language === "hinglish";
  const label = hi ? "स्रोत" : "Source";
  function reveal(index:number) {
    const panel = panels.current[index];
    if (panel) {
      panel.open = true;
      panel.querySelector("summary")?.focus({preventScroll:true});
      panel.scrollIntoView({block:"nearest"});
    }
  }
  return <div lang={hi ? "hi" : mixed ? "hi-Latn" : "en"}>
    <p className="whitespace-pre-wrap">{text.split(/(\[\d+\])/g).map((part,i) => {
      const index = Number(part.slice(1,-1))-1;
      if (!/^\[\d+\]$/.test(part) || !sources[index]) return part;
      return <button key={i} aria-controls={prefix+index} aria-label={label+" "+(index+1)}
        className="inline rounded bg-emerald-400/10 px-1 text-xs font-semibold text-emerald-300 hover:underline"
        onClick={() => reveal(index)}>{part}</button>;
    })}</p>
    {sources.map(({source,section,page,excerpt,passage_id},i) => (
      <details key={passage_id+i} id={prefix+i} ref={node => {panels.current[i]=node;}}
        className="group my-3 overflow-hidden rounded-xl border border-slate-700 bg-slate-950/50">
        <summary className="flex cursor-pointer list-none items-start gap-2.5 p-3 hover:bg-slate-800">
          <BookOpen size={17} className="mt-0.5 shrink-0 text-emerald-400"/>
          <span className="min-w-0 flex-1">
            <span lang="en" className="block font-semibold text-slate-100">[{i+1}] {source.title}</span>
            <span className="mt-1 block text-xs leading-relaxed text-slate-400">{source.publisher}</span>
            <span className="mt-1 block text-xs text-amber-200">
              {source.published ? (hi ? "ऐतिहासिक दस्तावेज़" : mixed ? "Purana document" : "Historical document")+" · "+source.published :
                hi ? "प्रकाशन की तारीख उपलब्ध नहीं है" : mixed ? "Publication date nahi di gayi" : "Undated document"}
            </span>
          </span>
          <ChevronDown size={17} className="mt-1 shrink-0 text-slate-400 group-open:rotate-180"/>
        </summary>
        <div className="border-t border-slate-800 p-3">
          <p className="text-xs font-medium text-slate-400">{page && (hi ? "पृष्ठ " : "Page ")+page+" · "}{section}</p>
          <blockquote lang="en" className="my-3 border-l-2 border-emerald-500/60 pl-3 text-slate-200">{excerpt}</blockquote>
          <a className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-300 hover:underline"
            href={source.url} target="_blank" rel="noopener noreferrer">
            {hi ? "आधिकारिक स्रोत खोलें" : mixed ? "Official source dekhein" : "Open official source"}<ArrowUpRight size={14}/>
          </a>
        </div>
      </details>
    ))}
  </div>;
}
