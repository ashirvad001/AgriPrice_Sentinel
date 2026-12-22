// src/components/AlertForm.tsx — Farmer alert configuration with Zod + WhatsApp preview
"use client";

import { useState, useRef } from "react";
import Link from "next/link";
import { useAuth } from "@/lib/auth-context";
import { useForm, useWatch } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from "@/components/ui/select";

import { requestError, useMarkets, useSubscribeAlert, type MarketSeries } from "@/lib/api";
import { CROPS } from "@/lib/crops";

// ═══════════════════════════════════════════════════════════════════════════════
// ZOD SCHEMA
// ═══════════════════════════════════════════════════════════════════════════════
const alertSchema = z.object({
  language: z.enum(["Hindi", "Punjabi", "Telugu", "Marathi", "Tamil"]),
  crops: z.array(z.string()).min(1, "Select at least one crop"),
  state: z.string().min(1, "Select a state"),
  district: z.string().min(1, "Select a district"),
  mandi: z.string().min(1, "Select a mandi"),
  threshold: z
    .number({ error: "Enter a price" })
    .positive("Price must be positive")
    .max(1_000_000, "Maximum ₹10,00,000"),
});

type AlertFormData = z.infer<typeof alertSchema>;

const LANGUAGES = [
  { value: "Hindi",   label: "🇮🇳 हिन्दी (Hindi)" },
  { value: "Punjabi", label: "🇮🇳 ਪੰਜਾਬੀ (Punjabi)" },
  { value: "Telugu",  label: "🇮🇳 తెలుగు (Telugu)" },
  { value: "Marathi", label: "🇮🇳 मराठी (Marathi)" },
  { value: "Tamil",   label: "🇮🇳 தமிழ் (Tamil)" },
];

const WHATSAPP_TEMPLATES: Record<string, (crop: string, price: number, mandi: string) => string> = {
  Hindi: (crop, price, mandi) =>
    `🌾 *AgriPrice Alert*\n\n` +
    `नमस्ते किसान भाई! 🙏\n\n` +
    `📊 *${crop}* का भाव *${mandi}* मंडी में\n` +
    `💰 ₹${price.toLocaleString("en-IN")}/क्विंटल से ऊपर पहुँच गया है!\n\n` +
    `— AgriPrice Sentinel`,
  Punjabi: (crop, price, mandi) =>
    `🌾 *AgriPrice Alert*\n\n` +
    `ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਕਿਸਾਨ ਵੀਰ! 🙏\n\n` +
    `📊 *${crop}* ਦਾ ਭਾਅ *${mandi}* ਮੰਡੀ ਵਿੱਚ\n` +
    `💰 ₹${price.toLocaleString("en-IN")}/ਕੁਇੰਟਲ ਤੋਂ ਉੱਪਰ ਪਹੁੰਚ ਗਿਆ!\n\n` +
    `— AgriPrice Sentinel`,
  Telugu: (crop, price, mandi) =>
    `🌾 *AgriPrice Alert*\n\n` +
    `నమస్కారం రైతు సోదరా! 🙏\n\n` +
    `📊 *${crop}* ధర *${mandi}* మండిలో\n` +
    `💰 ₹${price.toLocaleString("en-IN")}/క్వింటల్ దాటింది!\n\n` +
    `— AgriPrice Sentinel`,
  Marathi: (crop, price, mandi) =>
    `🌾 *AgriPrice Alert*\n\n` +
    `नमस्कार शेतकरी बांधवा! 🙏\n\n` +
    `📊 *${crop}* चा भाव *${mandi}* बाजारात\n` +
    `💰 ₹${price.toLocaleString("en-IN")}/क्विंटल वर पोहोचला!\n\n` +
    `— AgriPrice Sentinel`,
  Tamil: (crop, price, mandi) =>
    `🌾 *AgriPrice Alert*\n\n` +
    `வணக்கம் விவசாயி! 🙏\n\n` +
    `📊 *${crop}* விலை *${mandi}* சந்தையில்\n` +
    `💰 ₹${price.toLocaleString("en-IN")}/குவிண்டால் தாண்டியது!\n\n` +
    `— AgriPrice Sentinel`,
};

// ═══════════════════════════════════════════════════════════════════════════════
// COMPONENT
// ═══════════════════════════════════════════════════════════════════════════════
export default function AlertForm() {
  const catalog = useMarkets();
  const items = catalog.data ?? [];
  // Existing subscriptions only store crop + mandi. Never collapse two districts or grades.
  const counts = new Map<string, number>();
  const pair = (m: MarketSeries) => JSON.stringify([m.crop, m.mandi]).toLowerCase();
  for (const item of items) counts.set(pair(item), (counts.get(pair(item)) ?? 0) + 1);
  const eligible = items.filter(m => counts.get(pair(m)) === 1);
  if (!eligible.length) return (
    <div className="space-y-3 text-sm text-slate-300">
      <p>{catalog.isLoading ? "Loading markets…" : "No uniquely identifiable markets available for alerts."}</p>
      {catalog.isError && <button onClick={() => void catalog.refetch()} className="underline">Retry alert markets</button>}
      <Button disabled>Subscribe to Alerts</Button>
    </div>
  );
  return <MarketAlertForm markets={eligible} />;
}

function MarketAlertForm({ markets }: { markets: MarketSeries[] }) {
  const STATES = [...new Set(markets.map(m => m.state))];
  const getDistricts = (state: string) => [...new Set(markets.filter(m => m.state === state).map(m => m.district))];
  const getMandis = (state: string, district: string) => [...new Set(markets.filter(m =>
    m.state === state && m.district === district).map(m => m.mandi))];
  const { user, token, isDemo } = useAuth();
  const [failure, setFailure] = useState("");
  const submitting = useRef(false);
  const confirmed = useRef(new Set<string>());
  const [submittedFor, setSubmittedFor] = useState<string | null>(null);
  const [selectedState, setSelectedState] = useState(STATES[0]);
  const [selectedDistrict, setSelectedDistrict] = useState(getDistricts(STATES[0])[0]);

  const subscribeMutation = useSubscribeAlert();

  const {
    register,
    handleSubmit,
    control,
    setValue,
    formState: { errors, isSubmitting },
  } = useForm<AlertFormData>({
    resolver: zodResolver(alertSchema),
    defaultValues: {
      language: "Hindi",
      crops: [],
      state: STATES[0],
      district: getDistricts(STATES[0])[0],
      mandi: getMandis(STATES[0], getDistricts(STATES[0])[0])[0],
    },
  });

  const watchAll = useWatch({ control });
  const districts = getDistricts(selectedState);
  const mandis = getMandis(selectedState, selectedDistrict);

  const available = markets.filter(m => m.state === selectedState && m.district === selectedDistrict && m.mandi === watchAll.mandi);

  // WhatsApp preview text
  const previewCrop = watchAll.crops?.[0];
  const previewMsg = previewCrop && watchAll.threshold && watchAll.mandi
    ? WHATSAPP_TEMPLATES[watchAll.language || "Hindi"](previewCrop, watchAll.threshold, watchAll.mandi)
    : "Select a crop and enter a threshold to preview the message.";

  const onSubmit = async (data: AlertFormData) => {
    if (submitting.current || !token || !user || isDemo) return;
    if (data.crops.some(crop => !available.some(m => m.crop === crop))) {
      setFailure("The selected market changed. Choose a listed crop.");
      return;
    }
    submitting.current = true;
    setFailure("");
    const saved: string[] = [];
    try {
      for (const crop of data.crops) {
        const payload = { crop, mandi: data.mandi, threshold_price: data.threshold };
        // A retry after partial success must only post the outstanding crops.
        const key = JSON.stringify([user.phone, payload]);
        if (!confirmed.current.has(key)) {
          await subscribeMutation.mutateAsync({ payload, token });
          confirmed.current.add(key);
        }
        saved.push(crop);
      }
      setSubmittedFor(user.phone);
    } catch (error) {
      const partial = saved.length ? `Saved ${saved.join(", ")}. ` : "";
      setFailure(partial + `${data.crops[saved.length]} was not confirmed. ` + requestError(error, "Subscription"));
    } finally {
      submitting.current = false;
    }
  };

  // ── Crop toggle ───────────────────────────────────────────────────────
  const toggleCrop = (cropName: string) => {
    const current = watchAll.crops || [];
    const next = current.includes(cropName)
      ? current.filter((c) => c !== cropName)
      : [...current, cropName];
    setValue("crops", next, { shouldValidate: true });
  };

  const canSubscribe = !!token && !!user && !isDemo;
  if (canSubscribe && submittedFor === user.phone) {
    return (
      <Card className="bg-slate-800/60 border-emerald-500/30 max-w-2xl mx-auto">
        <CardContent className="pt-8 pb-8 text-center">
          <div className="text-5xl mb-4">✅</div>
          <h3 className="text-2xl font-bold text-white mb-2">Subscription saved</h3>
          <p className="text-slate-400 mb-4">
            Your account now has a price threshold for{" "}
            <span className="text-white font-semibold">{watchAll.crops?.join(", ")}</span> at{" "}
            <span className="text-white font-semibold">{watchAll.mandi}</span>. Delivery has not been confirmed.
          </p>
          <Button onClick={() => setSubmittedFor(null)} variant="outline" className="border-emerald-500/30 text-emerald-400 hover:bg-emerald-500/10">
            Configure Another Alert
          </Button>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-5 gap-6">
      {/* ── LEFT: FORM ──────────────────────────────────────────────── */}
      <Card className="lg:col-span-3 bg-slate-800/60 border-slate-700/50">
        <CardHeader>
          <CardTitle className="text-xl text-white flex items-center gap-2">
            🔔 Configure Price Alerts
          </CardTitle>
          <CardDescription className="text-slate-400">
            Save a threshold for your account. Delivery depends on the alert service.
          </CardDescription>
        </CardHeader>

        <CardContent>
          <form onSubmit={event => {
            if (submitting.current) event.preventDefault();
            else void handleSubmit(onSubmit)(event);
          }} className="space-y-5">
            {canSubscribe ? (
              <p className="text-sm text-slate-300">Account phone ending in {user.phone.slice(-4)}</p>
            ) : (
              <p className="text-sm text-amber-300">
                {isDemo && "Preview only. "}
                <Link href="/login" className="underline">Sign in</Link> to subscribe to alerts.
              </p>
            )}
            <fieldset disabled={isSubmitting} className="space-y-5 min-w-0">
            {/* Language */}
            <div className="space-y-1.5">
              <Label className="text-slate-300 text-sm">Preview language only</Label>
              <Select
                value={watchAll.language}
                onValueChange={(v) => setValue("language", v as AlertFormData["language"])}
              >
                <SelectTrigger className="bg-slate-900/80 border-slate-600/50 text-white">
                  <SelectValue placeholder="Select language" />
                </SelectTrigger>
                <SelectContent className="bg-slate-800 border-slate-600/50">
                  {LANGUAGES.map((lang) => (
                    <SelectItem key={lang.value} value={lang.value} className="text-white hover:bg-slate-700">
                      {lang.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            {/* Crop Multi-Select */}
            <div className="space-y-1.5">
              <Label className="text-slate-300 text-sm">
                Crops <span className="text-slate-500">(select multiple)</span>
              </Label>
              <div className="grid grid-cols-4 sm:grid-cols-4 gap-2 max-h-40 overflow-y-auto p-1">
                {available.map(market => {
                  const crop = CROPS.find(c => c.name === market.crop) ?? { name: market.crop, emoji: "🌿" };
                  const selected = watchAll.crops?.includes(crop.name);
                  return (
                    <button
                      key={crop.name}
                      aria-pressed={!!selected}
                      type="button"
                      onClick={() => toggleCrop(crop.name)}
                      className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                        selected
                          ? "bg-emerald-500/20 border border-emerald-500/40 text-emerald-300"
                          : "bg-slate-900/60 border border-slate-600/30 text-slate-400 hover:border-slate-500/50 hover:text-slate-300"
                      }`}
                    >
                      <span>{crop.emoji}</span>
                      <span>{crop.name}</span>
                    </button>
                  );
                })}
              </div>
              {errors.crops && <p className="text-red-400 text-xs">{errors.crops.message}</p>}
              {watchAll.crops && watchAll.crops.length > 0 && (
                <div className="flex flex-wrap gap-1 mt-1">
                  {watchAll.crops.map((c) => (
                    <Badge key={c} variant="secondary" className="bg-emerald-500/15 text-emerald-400 border-emerald-500/20 text-[10px]">
                      {c} ✕
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            {/* State / District / Mandi */}
            <div className="grid grid-cols-3 gap-3">
              <div className="space-y-1.5">
                <Label className="text-slate-300 text-sm">State</Label>
                <Select
                  value={selectedState}
                  onValueChange={(v) => {
                    if (!v) return;
                    setSelectedState(v);
                    const d = getDistricts(v)[0];
                    setSelectedDistrict(d);
                    setValue("state", v);
                    setValue("district", d);
                    setValue("crops", []);
                    setValue("mandi", getMandis(v, d)[0]);
                  }}
                >
                  <SelectTrigger className="bg-slate-900/80 border-slate-600/50 text-white text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-slate-800 border-slate-600/50">
                    {STATES.map((s) => (
                      <SelectItem key={s} value={s} className="text-white hover:bg-slate-700 text-xs">{s}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-slate-300 text-sm">District</Label>
                <Select
                  value={selectedDistrict}
                  onValueChange={(v) => {
                    if (!v) return;
                    setSelectedDistrict(v);
                    setValue("district", v);
                    setValue("crops", []);
                    setValue("mandi", getMandis(selectedState, v)[0]);
                  }}
                >
                  <SelectTrigger className="bg-slate-900/80 border-slate-600/50 text-white text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-slate-800 border-slate-600/50">
                    {districts.map((d) => (
                      <SelectItem key={d} value={d} className="text-white hover:bg-slate-700 text-xs">{d}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-slate-300 text-sm">Mandi</Label>
                <Select
                  value={watchAll.mandi}
                  onValueChange={(v) => { if (v) { setValue("crops", []); setValue("mandi", v); } }}
                >
                  <SelectTrigger className="bg-slate-900/80 border-slate-600/50 text-white text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-slate-800 border-slate-600/50">
                    {mandis.map((m) => (
                      <SelectItem key={m} value={m} className="text-white hover:bg-slate-700 text-xs">{m}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            {/* Threshold */}
            <div className="space-y-1.5">
              <Label htmlFor="threshold" className="text-slate-300 text-sm">
                Alert Threshold (₹/quintal)
              </Label>
              <div className="flex items-center gap-2">
                <span className="text-slate-400 text-sm whitespace-nowrap">Alert me when price &gt;</span>
                <div className="flex">
                  <span className="inline-flex items-center px-2.5 text-sm text-slate-400 bg-slate-900 border border-r-0 border-slate-600/50 rounded-l-md">
                    ₹
                  </span>
                  <Input
                    id="threshold"
                    type="number"
                    step="any"
                    className="w-32 rounded-l-none bg-slate-900/80 border-slate-600/50 text-white"
                    {...register("threshold", { valueAsNumber: true })}
                  />
                </div>
              </div>
              {errors.threshold && <p className="text-red-400 text-xs">{errors.threshold.message}</p>}
            </div>

            </fieldset>
            {failure && <p role="alert" className="text-sm text-red-300">
              {failure} <Link href="/login" className="underline">Sign in</Link>
            </p>}
            {/* Submit */}
            <Button
              type="submit"
              disabled={isSubmitting || !canSubscribe}
              className="w-full bg-emerald-600 hover:bg-emerald-500 text-white font-semibold py-5 text-base shadow-lg shadow-emerald-500/20"
            >
              {isSubmitting ? (
                <span className="flex items-center gap-2">
                  <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Subscribing…
                </span>
              ) : (
                "🔔 Subscribe to Alerts"
              )}
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* ── RIGHT: WHATSAPP PREVIEW ─────────────────────────────────── */}
      <Card className="lg:col-span-2 bg-slate-800/60 border-slate-700/50 h-fit lg:sticky lg:top-28">
        <CardHeader className="pb-3">
          <CardTitle className="text-base text-white flex items-center gap-2">
            <span className="w-6 h-6 bg-emerald-500 rounded-full flex items-center justify-center text-xs">💬</span>
            WhatsApp Preview
          </CardTitle>
          <CardDescription className="text-slate-500 text-xs">
            Example only. Language selection affects this preview.
          </CardDescription>
        </CardHeader>

        <CardContent>
          {/* Phone mockup */}
          <div className="bg-[#0b141a] rounded-2xl overflow-hidden border border-slate-700/30">
            {/* WhatsApp header */}
            <div className="bg-[#1f2c34] px-4 py-3 flex items-center gap-3">
              <div className="w-8 h-8 bg-emerald-600 rounded-full flex items-center justify-center text-xs font-bold text-white">
                AS
              </div>
              <div>
                <div className="text-sm font-medium text-white">AgriPrice Sentinel</div>
                <div className="text-[10px] text-emerald-400">Preview</div>
              </div>
            </div>

            {/* Chat area */}
            <div className="p-3 bg-[url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0MCIgaGVpZ2h0PSI0MCIgb3BhY2l0eT0iMC4wNSI+PHBhdGggZD0iTTAgMGg0MHY0MEgweiIgZmlsbD0ibm9uZSIvPjxwYXRoIGQ9Ik0yMCAyMGwyMCAyMEgweiIgZmlsbD0iIzEwYjk4MSIvPjwvc3ZnPg==')]">
              {/* Message bubble - scrollable */}
              <div className="bg-[#005c4b] rounded-xl rounded-tl-sm p-3 max-w-[90%] ml-auto shadow-sm">
                <div className="max-h-[220px] overflow-y-auto">
                  <div className="text-[11px] text-emerald-100/90 whitespace-pre-line leading-relaxed font-sans">
                    {previewMsg}
                  </div>
                </div>
                <div className="text-right mt-1">
                  <span className="text-[9px] text-emerald-200/40">
                    Preview only
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Info text */}
          <div className="mt-3 space-y-1.5">
            <div className="flex items-center gap-2 text-[10px] text-slate-500">
              <span className="w-1 h-1 bg-emerald-500 rounded-full" />
              Only the crop, mandi and price threshold are saved.
            </div>
            <div className="flex items-center gap-2 text-[10px] text-slate-500">
              <span className="w-1 h-1 bg-emerald-500 rounded-full" />
              Preview language {watchAll.language || "Hindi"}
            </div>
            <div className="flex items-center gap-2 text-[10px] text-slate-500">
              <span className="w-1 h-1 bg-emerald-500 rounded-full" />
              The alert service currently uses English.
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
