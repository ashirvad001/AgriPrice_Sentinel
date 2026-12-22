// A preview profile lives only in React state. It has no token or saved market data.
export const demoProfile = {
  phone: "",
  full_name: "Demo Farmer",
  location: "Indore, Madhya Pradesh",
  crops: ["Wheat", "Gram"],
};

export function clearLegacyDemo() {
  if (localStorage.getItem("auth_token") === "demo_token_placeholder") {
    localStorage.removeItem("auth_token");
    localStorage.removeItem("auth_user");
  }
  for (const key of ["demoMode", "demo_prices", "demo_predictions"]) {
    localStorage.removeItem(key);
  }
}
