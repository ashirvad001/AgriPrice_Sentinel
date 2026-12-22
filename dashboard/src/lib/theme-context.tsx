"use client";
/**
 * lib/theme-context.tsx
 * ─────────────────────
 * Global light/dark theme context with localStorage persistence.
 * Applies the "dark" class to <html> for Tailwind dark: variant support.
 */

import {
  createContext,
  useContext,
  useSyncExternalStore,
  useEffect,
  useCallback,
  type ReactNode,
} from "react";

type Theme = "light" | "dark";

interface ThemeState {
  theme: Theme;
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeState>({
  theme: "light",
  toggleTheme: () => {},
});

const STORAGE_KEY = "theme";

function subscribe(callback: () => void) {
  window.addEventListener("storage", callback);
  window.addEventListener("theme-change", callback);
  return () => {
    window.removeEventListener("storage", callback);
    window.removeEventListener("theme-change", callback);
  };
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const theme: Theme = useSyncExternalStore(subscribe, () =>
    localStorage.getItem(STORAGE_KEY) === "dark" ? "dark" : "light", () => "light");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const toggleTheme = useCallback(() => {
    localStorage.setItem(STORAGE_KEY, theme === "light" ? "dark" : "light");
    window.dispatchEvent(new Event("theme-change"));
  }, [theme]);

  return (
    <ThemeContext.Provider value={{ theme, toggleTheme }}>
      {children}
    </ThemeContext.Provider>
  );
}

export const useTheme = () => useContext(ThemeContext);
