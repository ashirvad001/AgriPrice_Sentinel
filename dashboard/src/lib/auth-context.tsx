"use client";
import { createContext, useContext, useState, useEffect, useSyncExternalStore, type ReactNode } from "react";
import { clearLegacyDemo, demoProfile } from "./demo-mode";
import { z } from "zod";

const profileSchema = z.object({
  phone: z.string().regex(/^\d{10,15}$/),
  full_name: z.string().nullable().default(null),
  location: z.string().optional(),
  crops: z.array(z.string()).optional(),
  avatar: z.string().optional(),
});
export type UserProfile = z.infer<typeof profileSchema>;

interface AuthState {
  user: UserProfile | null;
  token: string | null;
  isLoading: boolean;
  isLoggedIn: boolean;
  isDemo: boolean;
  preview: () => void;
  login: (token: string, user: UserProfile) => void;
  logout: () => void;
  updateProfile: (updates: Partial<UserProfile>) => void;
}

const AuthContext = createContext<AuthState | null>(null);
const changed = () => window.dispatchEvent(new Event("auth-change"));

function subscribe(callback: () => void) {
  window.addEventListener("storage", callback);
  window.addEventListener("auth-change", callback);
  return () => {
    window.removeEventListener("storage", callback);
    window.removeEventListener("auth-change", callback);
  };
}

function readProfile(value: string | null): UserProfile | null {
  if (!value) return null;
  try {
    return profileSchema.parse(JSON.parse(value));
  } catch {
    return null;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const savedToken = useSyncExternalStore(subscribe, () => localStorage.getItem("auth_token"), () => undefined);
  const savedProfile = useSyncExternalStore(subscribe, () => localStorage.getItem("auth_user"), () => null);
  const [demo, setDemo] = useState<UserProfile | null>(null);

  useEffect(clearLegacyDemo, []);
  const token = demo || savedToken === "demo_token_placeholder" ? null : savedToken ?? null;
  const user = demo ?? (token ? readProfile(savedProfile) : null);

  function login(value: string, account: UserProfile) {
    setDemo(null);
    const saved = readProfile(localStorage.getItem("profile_" + account.phone));
    const profile = saved?.phone === account.phone ? saved : account;
    localStorage.setItem("auth_user", JSON.stringify(profile));
    localStorage.setItem("auth_token", value);
    changed();
  }

  function logout() {
    if (demo) {
      setDemo(null);
      return;
    }
    localStorage.removeItem("auth_token");
    localStorage.removeItem("auth_user");
    changed();
  }

  function updateProfile(updates: Partial<UserProfile>) {
    if (!user) return;
    const next = { ...user, ...updates, phone: user.phone };
    if (demo) return setDemo(next);
    localStorage.setItem("auth_user", JSON.stringify(next));
    localStorage.setItem("profile_" + user.phone, JSON.stringify(next));
    changed();
  }

  return (
    <AuthContext.Provider value={{
      user, token, isLoading: savedToken === undefined, isLoggedIn: !!user,
      isDemo: !!demo, preview: () => setDemo(demoProfile), login, logout, updateProfile,
    }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const auth = useContext(AuthContext);
  if (!auth) throw new Error("AuthProvider is missing");
  return auth;
}
