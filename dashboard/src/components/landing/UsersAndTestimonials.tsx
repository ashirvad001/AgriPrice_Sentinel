"use client";
import { Tractor, TrendingUp, BookOpen } from "lucide-react";

const users = [
  { icon: Tractor, title: "Farmers", desc: "Review reported prices and available forecasts before selling.", color: "bg-green-100 text-green-600 dark:bg-green-900/40 dark:text-green-400", border: "border-green-200 dark:border-green-800" },
  { icon: TrendingUp, title: "Traders", desc: "Compare dated observations across market selections.", color: "bg-blue-100 text-blue-600 dark:bg-blue-900/40 dark:text-blue-400", border: "border-blue-200 dark:border-blue-800" },
  { icon: BookOpen, title: "Analysts", desc: "Examine price history and available crop-level explanations.", color: "bg-purple-100 text-purple-600 dark:bg-purple-900/40 dark:text-purple-400", border: "border-purple-200 dark:border-purple-800" },
];

const guide = [
  { name: "Reported prices", role: "Market records", avatar: "🌾", text: "Check the mandi and observation date before comparing prices. A missing record is shown as unavailable." },
  { name: "Price forecasts", role: "Model estimates", avatar: "📈", text: "A forecast estimates future prices. The range reflects uncertainty and actual prices can differ." },
  { name: "Price alerts", role: "Saved thresholds", avatar: "🔔", text: "Sign in to save a threshold for a crop and mandi. A saved subscription does not confirm message delivery." },
];

export default function UsersAndTestimonials() {
  return (
    <>
      {/* Benefits */}
      <section className="py-20 md:py-24 bg-white dark:bg-slate-950 transition-colors duration-300">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-center max-w-2xl mx-auto mb-14">
            <span className="inline-block px-3 py-1 text-xs font-semibold bg-green-100 dark:bg-green-900/40 text-green-700 dark:text-green-400 rounded-full mb-4">Who Benefits</span>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 dark:text-white mb-4">Built for Everyone in Agriculture</h2>
          </div>
          <div className="grid md:grid-cols-3 gap-6">
            {users.map((u, i) => (
              <div key={i} className={`rounded-2xl border ${u.border} p-8 text-center hover:shadow-lg hover:-translate-y-1 transition-all duration-300 bg-white dark:bg-slate-900`}>
                <div className={`w-16 h-16 rounded-2xl ${u.color} flex items-center justify-center mx-auto mb-5`}>
                  <u.icon className="h-8 w-8" />
                </div>
                <h3 className="text-xl font-bold text-gray-900 dark:text-white mb-2">{u.title}</h3>
                <p className="text-sm text-gray-500 dark:text-slate-400">{u.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Data guide */}
      <section id="data-guide" className="py-20 md:py-24 bg-gradient-to-b from-green-50 to-white dark:from-slate-900 dark:to-slate-950 transition-colors duration-300">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-center max-w-2xl mx-auto mb-14">
            <span className="inline-block px-3 py-1 text-xs font-semibold bg-green-100 dark:bg-green-900/40 text-green-700 dark:text-green-400 rounded-full mb-4">Data guide</span>
            <h2 className="text-3xl sm:text-4xl font-extrabold text-gray-900 dark:text-white mb-4">Reading market information</h2>
          </div>
          <div className="grid md:grid-cols-3 gap-6">
            {guide.map((t, i) => (
              <div key={i} className="bg-white dark:bg-slate-900 rounded-2xl border border-green-100 dark:border-slate-800 p-6 shadow-sm hover:shadow-lg transition-shadow">
                <div className="flex items-center gap-3 mb-4">
                  <div className="w-12 h-12 rounded-full bg-green-100 dark:bg-green-900/40 flex items-center justify-center text-2xl">{t.avatar}</div>
                  <div>
                    <p className="font-bold text-gray-900 dark:text-white text-sm">{t.name}</p>
                    <p className="text-xs text-gray-500 dark:text-slate-400">{t.role}</p>
                  </div>
                </div>
                <p className="text-sm text-gray-600 dark:text-slate-400 leading-relaxed ">{t.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </>
  );
}
