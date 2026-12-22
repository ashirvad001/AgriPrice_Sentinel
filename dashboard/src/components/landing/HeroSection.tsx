"use client";
import WheatSparkline from "@/components/WheatSparkline";
import { useRouter } from "next/navigation";
import { ArrowRight, Play } from "lucide-react";
import { useAuth } from "@/lib/auth-context";

export default function HeroSection() {
  const router = useRouter();
  const { preview } = useAuth();

  const handleViewDemo = () => {
    preview();
    router.push("/dashboard");
  };

  return (
    <section className="relative pt-28 pb-20 md:pt-36 md:pb-28 overflow-hidden bg-gradient-to-br from-green-50 via-white to-emerald-50 dark:from-slate-950 dark:via-slate-900 dark:to-slate-950 transition-colors duration-300">
      {/* Background decoration */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        <div className="absolute -top-40 -right-40 w-[500px] h-[500px] rounded-full bg-green-100/40 dark:bg-green-900/10 blur-3xl" />
        <div className="absolute -bottom-40 -left-40 w-[400px] h-[400px] rounded-full bg-emerald-100/50 dark:bg-emerald-900/10 blur-3xl" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] rounded-full bg-lime-50/30 dark:bg-lime-950/10 blur-3xl" />
      </div>

      <div className="relative max-w-7xl mx-auto px-4 sm:px-6">
        <div className="grid lg:grid-cols-2 gap-12 items-center">
          {/* Left: Copy */}
          <div className="space-y-6">
            <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold bg-green-100 dark:bg-green-900/40 text-green-700 dark:text-green-400 border border-green-200 dark:border-green-800">
              🌾 Powered by Machine Learning
            </span>
            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold leading-tight text-gray-900 dark:text-white">
              Smart Crop Price Insights for{" "}
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-green-600 to-emerald-600 dark:from-green-400 dark:to-emerald-400">
                Better Farming Decisions
              </span>
            </h1>
            <p className="text-lg sm:text-xl text-gray-600 dark:text-slate-400 max-w-xl leading-relaxed">
              Explore reported mandi prices and available forecasts for your crops.
            </p>
            <div className="flex flex-col sm:flex-row gap-3 pt-2">
              <button
                onClick={() => router.push("/dashboard")}
                className="inline-flex items-center justify-center gap-2 px-7 py-3.5 text-base font-bold text-white bg-green-600 rounded-xl hover:bg-green-700 shadow-lg shadow-green-200 dark:shadow-green-900/40 hover:shadow-green-300 dark:hover:shadow-green-800/40 transition-all hover:-translate-y-0.5"
              >
                Go to Dashboard <ArrowRight className="h-5 w-5" />
              </button>
              <button
                onClick={handleViewDemo}
                className="inline-flex items-center justify-center gap-2 px-7 py-3.5 text-base font-bold text-green-700 dark:text-green-400 bg-white dark:bg-slate-800 border-2 border-green-200 dark:border-green-800 rounded-xl hover:border-green-400 dark:hover:border-green-600 hover:bg-green-50 dark:hover:bg-slate-700 transition-all"
              >
                <Play className="h-5 w-5" /> Preview with demo profile
              </button>
            </div>
            {/* Trust badges */}
            <div className="flex items-center gap-6 pt-4 text-sm text-gray-500 dark:text-slate-500">
              <span className="flex items-center gap-1">✅ Free to use</span>
              <span className="flex items-center gap-1">📊 16 Crops</span>
              <span className="flex items-center gap-1">🏪 Mandi history</span>
            </div>
          </div>

          {/* Right: Dashboard mockup */}
          <div className="relative">
            <div className="relative bg-white dark:bg-slate-800 rounded-2xl shadow-2xl shadow-green-100 dark:shadow-black/30 border border-green-100 dark:border-slate-700 p-4 transform lg:rotate-1 hover:rotate-0 transition-transform duration-500">
              <WheatSparkline />
            </div>
            {/* Floating cards */}
            <div className="absolute -bottom-4 -left-4 bg-white dark:bg-slate-800 rounded-xl shadow-lg border border-green-100 dark:border-slate-700 px-4 py-3 flex items-center gap-3 animate-bounce-slow">
              <div className="w-10 h-10 rounded-full bg-green-100 dark:bg-green-900/40 flex items-center justify-center text-green-600 dark:text-green-400 font-bold text-lg">📈</div>
              <div>
                <p className="text-xs text-gray-500 dark:text-slate-400">Crop prices</p>
                <p className="text-sm font-bold text-green-700 dark:text-green-400">View forecasts</p>
              </div>
            </div>
            <div className="absolute -top-4 -right-4 bg-white dark:bg-slate-800 rounded-xl shadow-lg border border-green-100 dark:border-slate-700 px-4 py-3 flex items-center gap-3">
              <div className="w-10 h-10 rounded-full bg-emerald-100 dark:bg-emerald-900/40 flex items-center justify-center text-emerald-600 dark:text-emerald-400 font-bold text-lg">🔔</div>
              <div>
                <p className="text-xs text-gray-500 dark:text-slate-400">Smart Alert</p>
                <p className="text-sm font-bold text-gray-800 dark:text-white">Set a threshold</p>
              </div>
            </div>
          </div>
        </div>
      </div>

      <style jsx>{`
        @keyframes bounce-slow { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)} }
        .animate-bounce-slow { animation: bounce-slow 3s ease-in-out infinite; }
      `}</style>
    </section>
  );
}
