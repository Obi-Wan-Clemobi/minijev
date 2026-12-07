// The adapter between the page's flow model (the JSON of src/minijev/flows.py) and astral's workflow JSON.
// It ports astral.flows.from_minijev and its reverse. The page keeps the minijev model; this file converts at the API
// boundary. A `decide` step is a page step. A step of another spell (generate, command, claude, check, a ladder) is shown
// and kept as it is (Step.raw), and not edited: toAstral writes it back unchanged.
// Score answers are level indexes in the page and level names in astral.
import type { Answer, Decision, Flow, RunEnd, RunEvent, Spell, Step, SubQuestion, Transition } from "./flow";

type AQuestion = { id?: string; type: string; instructions: string; criteria?: unknown; options_from?: { step: string; map: Record<string, unknown> } };
type AEdge = { when?: { answer?: Answer; question?: string; confidence_gte?: number; confidence_lt?: number; accepted?: boolean }; to: string };
type AStep = { decide?: { questions: AQuestion[] }; edges?: AEdge[]; [spell: string]: unknown };
export type AstralFlow = {
  workflow: string; version: number; summary: string; description: string; start: string; inputs?: unknown;
  steps: Record<string, AStep>; examples?: { query: string; expect: Record<string, Answer> }[];
  keeps?: string[]; ui?: { position?: Record<string, { x: number; y: number }> }; [key: string]: unknown;
};
const KNOWN = ["workflow", "version", "summary", "description", "start", "steps", "examples", "keeps", "ui"];

const names = (q: { criteria?: unknown }): string[] =>
  Array.isArray(q.criteria) ? (q.criteria as string[]) : q.criteria && typeof q.criteria === "object" ? Object.keys(q.criteria) : [];
const levelName = (q: { type: string; criteria?: unknown }, a: Answer): Answer =>
  q.type === "score" && typeof a === "number" && a >= 0 && a < names(q).length ? names(q)[a] : a;
const levelIndex = (q: { type: string; criteria?: unknown }, a: Answer): Answer => {
  if (q.type !== "score" || typeof a !== "string") return a;
  const i = names(q).indexOf(a);
  return i >= 0 ? i : a;
};

export function toAstral(flow: Flow): AstralFlow {
  // keys the page does not edit (state_from, opposite_of, choice_mode ...) come back from the step's own JSON (Step.raw)
  const qdict = (q: Step | SubQuestion, own: boolean, prev?: AQuestion): AQuestion => {
    const out: AQuestion = { ...(prev ?? {}), type: q.type, instructions: q.instructions };
    delete out.id; delete out.criteria; delete out.options_from;
    if (!own) out.id = (q as SubQuestion).id;
    if (q.criteria != null) out.criteria = q.criteria;
    const of = "options_from" in q ? q.options_from : null;
    if (of) {
      const src = flow.steps[of.step];
      const map: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(of.map)) map[src?.type === "score" && /^\d+$/.test(k) ? String(levelName(src, Number(k))) : k] = v;
      out.options_from = { step: of.step, map };
    }
    return out;
  };
  const steps: Record<string, AStep> = {}, position: Record<string, { x: number; y: number }> = {};
  for (const [sid, s] of Object.entries(flow.steps)) {
    const edges: AEdge[] = s.transitions.map((t) => {
      const tq = (t.from_question && (s.fanout ?? []).find((f) => f.id === t.from_question)) || s;
      const when: NonNullable<AEdge["when"]> = {};
      if (t.from_answer != null) when.answer = tq.type === "score" ? levelName(tq, t.from_answer) : t.from_answer;
      if (t.from_question) when.question = t.from_question;
      if (t.condition?.confidence_gte != null) when.confidence_gte = t.condition.confidence_gte;
      if (t.condition?.confidence_lt != null) when.confidence_lt = t.condition.confidence_lt;
      return Object.keys(when).length ? { when, to: t.target } : { to: t.target };
    });
    const raw = (s.raw ?? {}) as AStep, rawQs = raw.decide?.questions ?? [];
    steps[sid] = s.spell && s.raw ? raw
      : { ...raw, decide: { ...raw.decide, questions: [qdict(s, true, rawQs[0]), ...(s.fanout ?? []).map((f) => qdict(f, false, rawQs.find((x) => x.id === f.id)))] }, edges };
    if (s.position) position[sid] = s.position;
  }
  const examples = (flow.examples ?? []).map((ex) => ({
    query: ex.query,
    expect: Object.fromEntries(Object.entries(ex.expect).map(([sid, a]) => [sid, flow.steps[sid] ? levelName(flow.steps[sid], a) : a])),
  }));
  const out: AstralFlow = {
    inputs: { query: { type: "text", sensitivity: "private" } }, ...(flow.astral ?? {}),
    workflow: flow.id, version: parseInt(String(flow.version ?? "1").split(".")[0], 10) || 1, summary: flow.name ?? "",
    description: flow.description ?? "", start: flow.start, steps,
  };
  if (flow.keeps?.length) out.keeps = flow.keeps;
  if (examples.length) out.examples = examples;
  if (Object.keys(position).length) out.ui = { position };
  return out;
}

const SPELLS: Spell[] = ["claude", "generate", "command", "check"];

/** The page's view of a step of another spell: a summary line, its spell, and arrows from `on` or `edges`. */
function otherStep(sid: string, a: AStep, position: { x: number; y: number }): Step {
  const spell: Spell = SPELLS.find((k) => k === "check" ? Array.isArray(a.checks) && a.checks.length > 0 && !a.generate : a[k] != null) ?? "worker";
  const body = (a[spell] ?? {}) as Record<string, string>;
  const summary = spell === "claude" ? `Claude does: ${body.name} — ${body.instructions}`
    : spell === "generate" ? `generate: ${String(body.prompt ?? "").slice(0, 160)}`
    : spell === "command" ? `command ${body.command} (grant ${body.grant})`
    : spell === "check" ? `checks: ${(a.checks as string[]).join(", ")}`
    : `ladder: ${((a.ladder as string[]) ?? []).join(", ")}`;
  const transitions: Transition[] = a.edges?.length
    ? a.edges.map((e) => ({
      target: e.to, from_answer: e.when?.accepted === true ? "accepted" : e.when?.accepted === false ? "not accepted" : null,
      ...(e.when?.confidence_gte != null || e.when?.confidence_lt != null ? { condition: { confidence_gte: e.when.confidence_gte, confidence_lt: e.when.confidence_lt } } : {}),
    }))
    : Object.entries((a.on ?? {}) as Record<string, string>).map(([k, v]) => ({ from_answer: k, target: v }));
  return { id: sid, type: "noul", instructions: summary, position, transitions, spell, raw: a };
}

/** The page model of an astral workflow: decide steps are page steps, other spells are shown read-only. */
export function fromAstral(wf: AstralFlow): Flow {
  const sub = (q: AQuestion): SubQuestion => ({ id: q.id ?? "", type: q.type as SubQuestion["type"], instructions: q.instructions, ...(q.criteria != null ? { criteria: q.criteria as SubQuestion["criteria"] } : {}) });
  const ids = Object.keys(wf.steps);
  const steps: Record<string, Step> = {};
  ids.forEach((sid, i) => {
    const a = wf.steps[sid];
    if (!a.decide) { steps[sid] = otherStep(sid, a, wf.ui?.position?.[sid] ?? { x: 320 * i, y: 0 }); return; }
    const [own, ...rest] = a.decide.questions;
    const base = { type: own.type as Step["type"], criteria: own.criteria as Step["criteria"] };
    const typeOf = (qid: string | undefined) => (qid ? rest.find((f) => f.id === qid) : own) ?? own;
    const transitions: Transition[] = (a.edges ?? []).map((e) => {
      const w = e.when ?? {};
      const t: Transition = { target: e.to };
      if (w.answer !== undefined) t.from_answer = levelIndex(typeOf(w.question), w.answer);
      if (w.question) t.from_question = w.question;
      if (w.confidence_gte != null || w.confidence_lt != null)
        t.condition = { ...(w.confidence_gte != null ? { confidence_gte: w.confidence_gte } : {}), ...(w.confidence_lt != null ? { confidence_lt: w.confidence_lt } : {}) };
      return t;
    });
    const s: Step = { id: sid, type: base.type, instructions: own.instructions, position: wf.ui?.position?.[sid] ?? { x: 320 * i, y: 0 }, transitions, raw: a };
    if (base.criteria != null) s.criteria = base.criteria;
    if (own.options_from) {
      const src = wf.steps[own.options_from.step]?.decide?.questions[0];
      const map: Record<string, Record<string, string | null>> = {};
      for (const [k, v] of Object.entries(own.options_from.map)) map[src?.type === "score" ? String(levelIndex(src, k)) : k] = v as Record<string, string | null>;
      s.options_from = { step: own.options_from.step, map };
    }
    if (rest.length) s.fanout = rest.map(sub);
    steps[sid] = s;
  });
  const examples = (wf.examples ?? []).map((ex) => ({
    query: ex.query,
    expect: Object.fromEntries(Object.entries(ex.expect).map(([sid, a]) => [sid, wf.steps[sid]?.decide ? levelIndex(wf.steps[sid].decide!.questions[0], a) : a])),
  }));
  const astral = Object.fromEntries(Object.entries(wf).filter(([k]) => !KNOWN.includes(k)));
  return { id: wf.workflow, name: wf.summary, description: wf.description, version: String(wf.version), start: wf.start, steps,
    ...(examples.length ? { examples } : {}), ...(wf.keeps?.length ? { keeps: wf.keeps } : {}), ...(Object.keys(astral).length ? { astral } : {}) };
}

/** A run event from astral in the page's shape: Score answers and probabilities by level index, not by name. */
export function eventFromAstral(e: RunEvent, flow: Flow): RunEvent {
  const fix = (d: Decision): Decision => {
    const step = flow.steps[d.step];
    const q = d.question_id && d.question_id !== d.step ? step?.fanout?.find((f) => f.id === d.question_id) : step;
    if (!q || q.type !== "score") return d;
    const probabilities = d.probabilities ? Object.fromEntries(Object.entries(d.probabilities).map(([k, v]) => [String(levelIndex(q, k)), v])) : d.probabilities;
    return { ...d, answer: levelIndex(q, d.answer), probabilities };
  };
  if (e.event === "decision") return { ...fix(e), event: "decision" } as RunEvent;
  return { ...e, decisions: (e.decisions ?? []).map(fix) } as RunEnd;
}
