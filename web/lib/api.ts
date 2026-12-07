import { eventFromAstral, fromAstral, toAstral, type AstralFlow } from "./astralFlow";
import type { Flow, RunEvent } from "./flow";
import type { AskResponse, Fitted, Preset, Req, Settings } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
// The State machine page talks to the minijev flow endpoints or to `astral serve`: NEXT_PUBLIC_FLOWS_BACKEND=minijev|astral.
export const FLOWS_BACKEND: "minijev" | "astral" = process.env.NEXT_PUBLIC_FLOWS_BACKEND === "astral" ? "astral" : "minijev";
export const ASTRAL = process.env.NEXT_PUBLIC_ASTRAL_URL ?? "http://127.0.0.1:8787";
const TOKEN_KEY = "astral-token"; // sessionStorage only: never the URL or localStorage
export const astralToken = (): string => { try { return sessionStorage.getItem(TOKEN_KEY) ?? ""; } catch { return ""; } };
export const setAstralToken = (t: string) => { try { sessionStorage.setItem(TOKEN_KEY, t.trim()); } catch { /* storage off */ } };

function astralHeaders(): Record<string, string> {
  const token = astralToken();
  if (!token) throw new Error("Paste the token that `astral serve` printed");
  return { "content-type": "application/json", "X-Astral-Token": token };
}

async function callAstral<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(ASTRAL + path, { ...init, headers: { ...astralHeaders(), ...init?.headers } });
  } catch (e) {
    if (e instanceof Error && e.message.startsWith("Paste")) throw e;
    throw new Error(`Cannot reach astral serve at ${ASTRAL}. Start it, then paste its token.`);
  }
  if (!r.ok) {
    const body = (await r.json().catch(() => ({}))) as { error?: string };
    throw new Error(r.status === 401 ? "astral refused the token: paste the token of the current start" : body.error ?? `${r.status} ${r.statusText}`);
  }
  return r.status === 204 ? (undefined as T) : (r.json() as Promise<T>);
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(API + path, { ...init, headers: { "content-type": "application/json", ...init?.headers } });
  } catch {
    throw new Error(`Cannot reach the minijev API at ${API}. Start it: cd poc && uv run minijev serve --port 8000`);
  }
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    const detail = (body as { detail?: unknown }).detail;
    throw new Error(typeof detail === "string" ? detail : `${r.status} ${r.statusText}`);
  }
  return r.json() as Promise<T>;
}

const post = (body: unknown) => ({ method: "POST", body: JSON.stringify(body) });

export const api = {
  ask: (req: Req, settings: Settings, mode = "packed") => call<AskResponse>("/v1/ask", post({ ...req, settings, mode })),
  tree: (req: Req, settings: Settings) => call<TreeResponse>("/v1/tree", post({ ...req, settings })),
  compare: (req: Req, methods: string[]) => call<CompareResponse>("/v1/compare", post({ ...req, methods })),
  sameFormat: (req: Req, settings: Settings) => call<SameFormatResponse>("/v1/same_format", post({ ...req, settings })),
  presets: () => call<Preset[]>("/v1/presets"),
  criteria: () => call<Record<string, { question: string; criteria: { true: string; false: string } }>>("/v1/criteria"),
  results: () => call<Record<string, any>>("/v1/results"), // eslint-disable-line @typescript-eslint/no-explicit-any
  model: () => call<{ model: string; available: string[] }>("/v1/model"),
  calibration: () => call<{ model: string; mode: string; fitted: Fitted | null; selected_choice_mode: string | null }>("/v1/calibration"),
  setModel: (name: string) => call<{ model: string }>("/v1/model", post({ name })),
  flowTemplates: (): Promise<Flow[]> => FLOWS_BACKEND === "astral"
    ? callAstral<AstralFlow[]>("/v1/flows/templates").then((ts) => ts.flatMap((t) => { try { return [fromAstral(t)]; } catch { return []; } }))
    : call<Flow[]>("/v1/flows/templates"),
  flows: () => FLOWS_BACKEND === "astral"
    ? callAstral<{ id: string; name: string; saved: string }[]>("/v1/flows").then((fs) => fs.map((f) => ({ ...f, saved: f.saved.slice(0, 16).replace("T", " ") })))   // "2026-12-07 20:53"
    : call<{ id: string; name: string; saved: string }[]>("/v1/flows"),
  flow: (id: string): Promise<Flow> => FLOWS_BACKEND === "astral"
    ? callAstral<AstralFlow>(`/v1/flows/${encodeURIComponent(id)}`).then(fromAstral)
    : call<Flow>(`/v1/flows/${encodeURIComponent(id)}`),
  saveFlow: (flow: Flow) => FLOWS_BACKEND === "astral"
    ? callAstral<FlowCheck & { id: string }>("/v1/flows", post(toAstral(flow)))
    : call<FlowCheck & { id: string }>("/v1/flows", post(flow)),
  checkFlow: (flow: Flow) => FLOWS_BACKEND === "astral"
    ? callAstral<FlowCheck>("/v1/flows/check", post(toAstral(flow)))
    : call<FlowCheck>("/v1/flows/check", post(flow)),
  deleteFlow: (id: string) => FLOWS_BACKEND === "astral"
    ? callAstral<void>(`/v1/flows/${encodeURIComponent(id)}`, { method: "DELETE" })
    : fetch(`${API}/v1/flows/${encodeURIComponent(id)}`, { method: "DELETE" }),
  /** Start a run: the response streams JSON lines. Use `runEvent` on each parsed event. */
  runFlow: async (flow: Flow, query: string): Promise<Response> => FLOWS_BACKEND === "astral"
    ? fetch(`${ASTRAL}/v1/flows/run`, { method: "POST", headers: astralHeaders(), body: JSON.stringify({ flow: toAstral(flow), query }) })
    : fetch(`${API}/v1/flows/run`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ flow, query }) }),
  runEvent: (e: RunEvent, flow: Flow): RunEvent => (FLOWS_BACKEND === "astral" ? eventFromAstral(e, flow) : e),
};

export type FlowCheck = {
  errors: { step: string | null; message: string }[]; warnings: { step: string | null; message: string }[];
  // astral only: what a local worker does, what Claude does, and the work outside the flow that Claude keeps
  offloaded?: { step: string; spell: string }[]; claude?: { step: string; name: string; instructions: string }[]; keeps?: string[];
};

export type TreeBranch = {
  question: string; label: string; type: string; pointwise: boolean; head: number | null;
  length: number; start: number; positions: [number, number]; tokens: string[];
};
// A head is the question text that the items of one pointwise question share (the two-level tree, Task 4.1).
export type TreeHead = { question: string; length: number; start: number; positions: [number, number]; tokens: string[] };
export type TreeResponse = {
  prefix: { length: number; tokens: string[]; state_span: [number, number] };
  heads: TreeHead[]; branches: TreeBranch[]; total: number; max_position: number;
};

export type MethodResult = {
  seconds: number; output_tokens: number; answers: Record<string, string | null>;
  agrees_with_readout: number; parse_failures: number;
};
export type CompareResponse = { model: string; questions: Record<string, unknown>; methods: Record<string, MethodResult> };

export type Written = { ok: true; noul?: number; choice?: string; score?: number; probabilities?: Record<string, number>; sums_to_1?: boolean }
  | { ok: false; problem: string };
export type SameFormatResponse = {
  model: string;
  readout: { seconds: number; output_tokens: number; input_tokens: number; response: Record<string, any> }; // eslint-disable-line @typescript-eslint/no-explicit-any
  written: { seconds: number; output_tokens: number; prompt_tokens: number; token_budget: number; text: string;
    valid_json: boolean; answers: Record<string, Written>; usable: number };
  structured: { seconds: number; output_tokens: number; forced_tokens: number; prompt_tokens: number; text: string;
    valid_json: boolean; answers: Record<string, Written>; usable: number };
  compare: Record<string, { agree: boolean; note: string }>;
  compare_structured: Record<string, { agree: boolean; note: string }>;
  prompt: string;
};
