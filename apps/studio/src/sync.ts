// Keeps Studio windows in lock-step across ports (:3400, :3401, …) and browser windows.
// Every window joins a relay in the API (/studio/sync, WebSocket) that passes state
// patches, a snapshot for windows that join late, cache invalidation after server
// writes, frame readiness (so playback waits for every window) and a heartbeat.
import { CONFIG } from "./config";
import { API } from "./lib/api";

export const WINDOW_ID = Math.random().toString(36).slice(2, 10);
const params = new URLSearchParams(typeof location !== "undefined" ? location.search : "");
const clean = (v: string) => v.replace(/[^\w-]/g, "").slice(0, 24);
/** Layout slot of this window: ``?win=``, else the port's configured name. */
export const WINDOW_NAME = clean(params.get("win") || CONFIG.name || location.port || "main") || "main";
/** Layout for a window without a saved layout: ``?preset=``, else the port's default. */
export const WINDOW_PRESET = params.get("preset") || CONFIG.preset;
/** ``?sync=off``: a standalone window that neither follows nor moves the others (demos, screenshots). */
export const SYNC_OFF = params.get("sync") === "off";

export type SyncMessage =
  | { t: "hello"; from: string }
  | { t: "snapshot"; from: string; to: string; state: Record<string, unknown> }
  | { t: "patch"; from: string; patch: Record<string, unknown> }
  | { t: "invalidate"; from: string; frames: number[] | null }
  | { t: "ready"; from: string; frame: number }
  | { t: "ping"; from: string; name: string }
  | { t: "bye"; from: string }
  | { t: "published"; from: string; sid: string; run: string };

type Handlers = {
  snapshot: () => Record<string, unknown>;
  apply: (patch: Record<string, unknown>, kind: "patch" | "snapshot") => void;
  invalidate: (frames: number[] | null) => void;
  peersChanged: (peers: { id: string; name: string }[]) => void;
  peerLeft: (id: string) => void;
  /** The server made a new tracking result the active layer. */
  published: (sid: string) => void;
};

const peers = new Map<string, { name: string; seen: number }>();
const shown = new Map<string, number>();
let handlers: Handlers | null = null;
let socket: WebSocket | null = null;
let connectedOnce = false;
let gotSnapshot = false;
let joined: (state: Record<string, unknown> | null) => void = () => undefined;

/** Resolves with the state of an already open window, or null when this is the first one. */
export const firstSnapshot = new Promise<Record<string, unknown> | null>((resolve) => {
  joined = resolve;
  window.setTimeout(() => resolve(null), 1200);
});

function send(msg: SyncMessage) {
  if (socket?.readyState !== WebSocket.OPEN) return;
  try {
    socket.send(JSON.stringify(msg));
  } catch {
    /* closed meanwhile: the reconnect re-sends the whole state */
  }
}

export const peerList = () => [...peers.entries()].map(([id, p]) => ({ id, name: p.name }));

function notePeer(id: string, name: string) {
  const known = peers.get(id);
  peers.set(id, { name, seen: Date.now() });
  if (!known || known.name !== name) handlers?.peersChanged(peerList());
}

function dropPeer(id: string) {
  if (!peers.delete(id)) return;
  shown.delete(id);
  handlers?.peerLeft(id);
  handlers?.peersChanged(peerList());
}

function handle(msg: SyncMessage) {
  const h = handlers;
  if (!h || !msg || msg.from === WINDOW_ID) return;
  if (msg.t === "hello") {
    notePeer(msg.from, "…");
    send({ t: "snapshot", from: WINDOW_ID, to: msg.from, state: h.snapshot() });
    send({ t: "ping", from: WINDOW_ID, name: WINDOW_NAME });
  } else if (msg.t === "snapshot") {
    // Every open window answers a hello; the first answer is the state to join.
    if (msg.to !== WINDOW_ID || gotSnapshot) return;
    gotSnapshot = true;
    h.apply(msg.state, "snapshot");
    joined(msg.state);
  } else if (msg.t === "patch") h.apply(msg.patch, "patch");
  else if (msg.t === "invalidate") h.invalidate(msg.frames);
  else if (msg.t === "ready") {
    notePeer(msg.from, peers.get(msg.from)?.name ?? "…");
    shown.set(msg.from, msg.frame);
  } else if (msg.t === "ping") notePeer(msg.from, msg.name);
  else if (msg.t === "bye") dropPeer(msg.from);
  else if (msg.t === "published") h.published(msg.sid);
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}${API}/studio/sync?client=${WINDOW_ID}&name=${encodeURIComponent(WINDOW_NAME)}`);
  socket = ws;
  ws.onopen = () => {
    if (!connectedOnce) send({ t: "hello", from: WINDOW_ID });
    // After a reconnect (API restart) this window's state is the latest it knows: share it.
    else if (handlers) send({ t: "patch", from: WINDOW_ID, patch: handlers.snapshot() });
    connectedOnce = true;
    send({ t: "ping", from: WINDOW_ID, name: WINDOW_NAME });
  };
  ws.onmessage = (e) => {
    try {
      handle(JSON.parse(e.data as string));
    } catch {
      /* ignore malformed messages */
    }
  };
  ws.onclose = () => {
    if (socket === ws) socket = null;
    [...peers.keys()].forEach(dropPeer);
    window.setTimeout(connect, 1000);
  };
}

export function startSync(h: Handlers) {
  handlers = h;
  if (SYNC_OFF || typeof WebSocket === "undefined") {
    joined(null);
    return;
  }
  connect();
  window.setInterval(() => {
    send({ t: "ping", from: WINDOW_ID, name: WINDOW_NAME });
    for (const [id, p] of [...peers.entries()]) if (Date.now() - p.seen > 6000) dropPeer(id);
  }, 2000);
  window.addEventListener("pagehide", () => send({ t: "bye", from: WINDOW_ID }));
}

export const sendPatch = (patch: Record<string, unknown>) => send({ t: "patch", from: WINDOW_ID, patch });
export const sendInvalidate = (frames: number[] | null) => send({ t: "invalidate", from: WINDOW_ID, frames });
/** Tell the other windows this frame is fully shown here (LiDAR and camera). */
export const sendReady = (frame: number) => send({ t: "ready", from: WINDOW_ID, frame });
/** Whether every other window shows ``frame`` (playback waits for them). */
export const peersShow = (frame: number) => [...peers.keys()].every((id) => shown.get(id) === frame);

type ScreenDetailed = { availLeft: number; availTop: number; availWidth: number; availHeight: number };
type ScreenDetails = { screens: ScreenDetailed[]; currentScreen: ScreenDetailed };
const screenDetails = (window as unknown as { getScreenDetails?: () => Promise<ScreenDetails> }).getScreenDetails;

/**
 * Open another Studio window (another port, or this port with its own layout slot).
 * With Chrome's window-management permission it opens maximised on another monitor;
 * the first time, the permission is asked for after opening so the next one is placed.
 */
export async function openWindow(url: string, target: string) {
  let features = "popup,width=1440,height=900";
  let placed = false;
  try {
    const perm = await navigator.permissions.query({ name: "window-management" as PermissionName });
    if (perm.state === "granted" && screenDetails) {
      const d = await screenDetails.call(window);
      const other = d.screens.find((x) => x !== d.currentScreen);
      if (other) {
        features = `popup,left=${other.availLeft},top=${other.availTop},width=${other.availWidth},height=${other.availHeight}`;
        placed = true;
      }
    }
  } catch {
    /* no Window Management API */
  }
  const w = window.open(url, target, features);
  if (w && !placed) screenDetails?.call(window).catch(() => undefined);
  return !!w;
}

/** Same port, separate layout slot. */
export const sameOriginUrl = (name: string, preset: string) => `${location.pathname}?win=${encodeURIComponent(name)}&preset=${encodeURIComponent(preset)}`;
