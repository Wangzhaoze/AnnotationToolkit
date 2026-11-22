// Per-port settings served by nginx (/studio-config.json, see nginx.conf); the dev server has none.
export type StudioConfig = {
  /** Name of this port's window (layout slot, shown to the other windows). */
  name: string;
  /** Layout used when this port has no saved layout yet. */
  preset: string | null;
  /** All Studio ports with their default layout, e.g. :3400 dual-view and :3401 dual-edit. */
  peers: { url: string; preset: string }[];
};

export const CONFIG: StudioConfig = { name: "", preset: null, peers: [] };

const filled = (v: unknown) => (typeof v === "string" && v && !v.includes("${") ? v : "");

export async function loadConfig() {
  try {
    const r = await fetch("/studio-config.json", { cache: "no-store" });
    if (!r.ok) return;
    const raw = await r.json();
    CONFIG.name = filled(raw.name);
    CONFIG.preset = filled(raw.preset) || null;
    CONFIG.peers = filled(raw.peers).split(",").map((item) => item.trim()).filter(Boolean).map((item) => {
      const [url, preset] = item.split("=");
      return { url: url.trim(), preset: (preset ?? "review").trim() };
    });
  } catch {
    /* no config (dev server): defaults */
  }
}
