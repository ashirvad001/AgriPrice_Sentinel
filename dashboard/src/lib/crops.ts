// src/lib/crops.ts — Crop definitions, mandi cascade data, and seasonal calendar

export interface MandiInfo {
  name: string;
  district: string;
  state: string;
}

export interface CropInfo {
  name: string;
  emoji: string;
  season: "rabi" | "kharif" | "both";
  sowingMonth: number;   // 0-indexed
  harvestMonth: number;
}

export const CROPS: CropInfo[] = [
  { name: "Wheat",      emoji: "🌾", season: "rabi",   sowingMonth: 10, harvestMonth: 3 },
  { name: "Rice",       emoji: "🍚", season: "kharif", sowingMonth: 5,  harvestMonth: 10 },
  { name: "Maize",      emoji: "🌽", season: "kharif", sowingMonth: 5,  harvestMonth: 9 },
  { name: "Bajra",      emoji: "🫘", season: "kharif", sowingMonth: 6,  harvestMonth: 9 },
  { name: "Jowar",      emoji: "🌿", season: "both",   sowingMonth: 6,  harvestMonth: 10 },
  { name: "Ragi",       emoji: "🌱", season: "kharif", sowingMonth: 5,  harvestMonth: 10 },
  { name: "Barley",     emoji: "🪴", season: "rabi",   sowingMonth: 10, harvestMonth: 3 },
  { name: "Gram",       emoji: "🫛", season: "rabi",   sowingMonth: 9,  harvestMonth: 2 },
  { name: "Tur",        emoji: "🟤", season: "kharif", sowingMonth: 5,  harvestMonth: 11 },
  { name: "Moong",      emoji: "🟢", season: "kharif", sowingMonth: 6,  harvestMonth: 8 },
  { name: "Urad",       emoji: "⚫", season: "kharif", sowingMonth: 6,  harvestMonth: 9 },
  { name: "Groundnut",  emoji: "🥜", season: "kharif", sowingMonth: 5,  harvestMonth: 10 },
  { name: "Soybean",    emoji: "🫘", season: "kharif", sowingMonth: 5,  harvestMonth: 9 },
  { name: "Mustard",    emoji: "🟡", season: "rabi",   sowingMonth: 9,  harvestMonth: 2 },
  { name: "Cotton",     emoji: "☁️", season: "kharif", sowingMonth: 4,  harvestMonth: 11 },
  { name: "Sugarcane",  emoji: "🎋", season: "both",   sowingMonth: 1,  harvestMonth: 11 },
];

// State → District → Mandi cascade
export const MANDI_CASCADE: Record<string, Record<string, string[]>> = {
  "Uttar Pradesh": {
    "Lucknow":   ["Lucknow Mandi", "Alambagh Mandi"],
    "Agra":      ["Agra Mandi", "Khandari Mandi"],
    "Varanasi":  ["Varanasi Mandi"],
    "Kanpur":    ["Kalyanpur Mandi", "Kanpur Mandi"],
  },
  "Madhya Pradesh": {
    "Indore":    ["Indore Mandi", "Mhow Mandi"],
    "Bhopal":    ["Bhopal Mandi", "Sehore Mandi"],
    "Neemuch":   ["Neemuch Mandi"],
  },
  "Punjab": {
    "Ludhiana":  ["Ludhiana Mandi", "Khanna Mandi"],
    "Amritsar":  ["Amritsar Mandi", "Tarn Taran Mandi"],
    "Bathinda":  ["Bathinda Mandi"],
  },
  "Rajasthan": {
    "Jaipur":    ["Jaipur Mandi", "Chomu Mandi"],
    "Jodhpur":   ["Jodhpur Mandi"],
    "Kota":      ["Kota Mandi", "Bundi Mandi"],
  },
  "Maharashtra": {
    "Nashik":    ["Lasalgaon Mandi", "Nashik Mandi"],
    "Pune":      ["Pune Mandi", "Market Yard Pune"],
    "Nagpur":    ["Nagpur Mandi", "Kalamna Mandi"],
  },
  "Delhi": {
    "New Delhi": ["Azadpur Mandi", "Ghazipur Mandi", "Okhla Mandi"],
  },
  "Haryana": {
    "Karnal":    ["Karnal Mandi", "Gharaunda Mandi"],
    "Hisar":     ["Hisar Mandi"],
  },
  "Karnataka": {
    "Bangalore": ["Yeshwanthpur Mandi", "KR Market"],
    "Gulbarga":  ["Gulbarga Mandi"],
  },
  "Gujarat": {
    "Rajkot":    ["Rajkot Mandi", "Gondal Mandi"],
    "Ahmedabad": ["Ahmedabad Mandi"],
  },
  "Tamil Nadu": {
    "Chennai":   ["Koyambedu Mandi"],
    "Coimbatore": ["Coimbatore Mandi"],
  },
};

export const STATES = Object.keys(MANDI_CASCADE);

export function getDistricts(state: string): string[] {
  return Object.keys(MANDI_CASCADE[state] || {});
}

export function getMandis(state: string, district: string): string[] {
  return MANDI_CASCADE[state]?.[district] || [];
}

// Seasonal calendar annotations for chart
export const SEASON_ANNOTATIONS = [
  { month: "Nov–Feb", label: "Rabi Sowing → Growth", color: "#22c55e" },
  { month: "Mar–Apr", label: "Rabi Harvest", color: "#eab308" },
  { month: "Jun–Jul", label: "Kharif Sowing", color: "#3b82f6" },
  { month: "Sep–Nov", label: "Kharif Harvest", color: "#f97316" },
];
