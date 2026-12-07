import { describe, expect, it } from "vitest";
import ladder from "../../poc/flows/templates/work-ladder.json";
import tool from "../../poc/flows/templates/tool-selection.json";
import triage from "../../poc/flows/templates/customer-triage.json";
import { eventFromAstral, fromAstral, toAstral, type AstralFlow } from "../lib/astralFlow";
import { answersOf, connect, type Decision, type Flow, type RunEnd, type RunEvent } from "../lib/flow";

// null and a missing field mean the same in the flow JSON (null from_answer = any answer)
const plain = (x: unknown) => JSON.parse(JSON.stringify(x, (k, v) => (v === null || k === "raw" ? undefined : v)));
// The shape of astral's change-entry flow: a command, a decision with state_from, a generate step and a Claude part.
const CHANGE_ENTRY = {
  workflow: "change-entry", version: 1, summary: "Draft a changelog entry", description: "d", trigger: "A change is ready.",
  keeps: ["design decisions", "the final wording"], inputs: { query: { type: "text", sensitivity: "private" } }, start: "diff",
  steps: {
    diff: { command: { grant: "git-diff", command: "diff" }, on: { accepted: "route", exhausted: "ESCALATE" } },
    route: { decide: { questions: [{ type: "noul", instructions: "Is this visible to a user?" }], state_from: { DIFF: "diff" } },
      edges: [{ when: { answer: true, confidence_gte: 0.7 }, to: "draft" }, { to: "review" }] },
    draft: { generate: { prompt: "Write one entry.\n\n$diff" }, checks: ["lexical.grounded_terms"] },
    review: { claude: { name: "review the change", instructions: "Write the entry yourself." } },
  },
};
const FLOWS = { "work-ladder": ladder, "tool-selection": tool, "customer-triage": triage } as unknown as Record<string, Flow>;

describe("minijev flow <-> astral workflow", () => {
  for (const [name, f] of Object.entries(FLOWS)) {
    it(`${name}: the round trip gives the same flow`, () => {
      const back = fromAstral(toAstral(f));
      expect(plain(back.steps)).toEqual(plain(f.steps));
      expect([back.id, back.name, back.start, back.examples]).toEqual([f.id, f.name, f.start, f.examples]);
    });
  }

  it("a Score answer is a level name in astral and an index in the page", () => {
    const a = toAstral(FLOWS["customer-triage"]);
    const upset = FLOWS["customer-triage"].steps.upset;
    const levels = upset.criteria as string[];
    const answers = a.steps.upset.edges!.flatMap((e) => (e.when?.answer !== undefined ? [e.when.answer] : []));
    expect(answers.length).toBeGreaterThan(0);
    expect(answers.every((x) => levels.includes(x as string))).toBe(true);
  });

  it("the own question comes first, fan-out questions carry their id, and positions go to ui", () => {
    const a = toAstral(FLOWS["work-ladder"]);
    const own = FLOWS["work-ladder"].steps[FLOWS["work-ladder"].start];
    const qs = a.steps[own.id].decide!.questions;
    expect(qs[0].id).toBeUndefined();
    expect(qs.slice(1).map((q) => q.id)).toEqual((own.fanout ?? []).map((q) => q.id));
    expect(a.ui!.position![own.id]).toEqual(own.position);
  });

  it("shows the steps of other spells and writes them back unchanged", () => {
    const wf = JSON.parse(JSON.stringify(CHANGE_ENTRY)) as AstralFlow;
    const f = fromAstral(wf);
    expect(Object.fromEntries(Object.entries(f.steps).map(([k, s]) => [k, s.spell ?? "decide"]))).toEqual({ diff: "command", route: "decide", draft: "generate", review: "claude" });
    expect(f.steps.review.instructions).toMatch(/^Claude does: review the change/);
    expect(f.steps.diff.transitions.map((t) => [t.from_answer, t.target])).toEqual([["accepted", "route"], ["exhausted", "ESCALATE"]]);
    expect(f.keeps).toEqual(wf.keeps);
    const back = toAstral(f);
    expect(back.steps.diff).toEqual(wf.steps.diff);
    expect(back.steps.draft).toEqual(wf.steps.draft);
    expect(back.steps.review).toEqual(wf.steps.review);
    expect(back.steps.route).toEqual(wf.steps.route);
    expect(back.keeps).toEqual(wf.keeps);
    expect(back.inputs).toEqual(wf.inputs);
    expect((back as Record<string, unknown>).trigger).toBe(wf.trigger);
  });

  it("the arrows of another spell are not edited by the page", () => {
    const f = fromAstral(JSON.parse(JSON.stringify(CHANGE_ENTRY)) as AstralFlow);
    expect(connect(f, "review", null, "diff")).toBe(f);
    expect(answersOf(f.steps.diff)).toEqual(["accepted", "exhausted"]);
    expect(answersOf(f.steps.review)).toEqual([]);
  });

  it("run events: Score answers and probabilities return to level indexes", () => {
    const f = FLOWS["customer-triage"];
    const levels = f.steps.upset.criteria as string[];
    const d = { event: "decision", step: "upset", question_id: "upset", type: "score", answer: levels[2],
      probabilities: Object.fromEntries(levels.map((l, i) => [l, i / 10])) } as unknown as RunEvent;
    const out = eventFromAstral(d, f) as Decision;
    expect(out.answer).toBe(2);
    expect(Object.keys(out.probabilities!)).toEqual(levels.map((_, i) => String(i)));
    const end = eventFromAstral({ event: "end", status: "completed", step: null, decisions: [d as unknown as Decision] } as RunEnd, f) as RunEnd;
    expect(end.decisions[0].answer).toBe(2);
    const noul = { event: "decision", step: "urgent", question_id: "urgent", type: "noul", answer: true, probabilities: { yes: 1, no: 0 } } as unknown as RunEvent;
    expect(eventFromAstral(noul, f)).toEqual(noul);
  });
});
