import { describe, expect, it } from "vitest";
import ladder from "../../poc/flows/templates/work-ladder.json";
import tool from "../../poc/flows/templates/tool-selection.json";
import triage from "../../poc/flows/templates/customer-triage.json";
import { eventFromAstral, fromAstral, toAstral } from "../lib/astralFlow";
import type { Decision, Flow, RunEnd, RunEvent } from "../lib/flow";

// null and a missing field mean the same in the flow JSON (null from_answer = any answer)
const plain = (x: unknown) => JSON.parse(JSON.stringify(x, (_, v) => (v === null ? undefined : v)));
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

  it("refuses a step that is not a decide step", () => {
    const a = toAstral(FLOWS["tool-selection"]);
    const first = Object.keys(a.steps)[0];
    expect(() => fromAstral({ ...a, steps: { ...a.steps, [first]: { generate: { prompt: "x" } } } })).toThrow(/decide steps only/);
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
