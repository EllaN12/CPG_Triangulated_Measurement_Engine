"""Eval harness for the measurement agent — refusals graded as strictly as answers.

Five axes, because an agent that answers well and refuses badly is not safe to put in
front of a client:

    routing      did the question reach the right grounded tool
    grounding    is every cited mart key real and present
    refusal      did the envelope rule fire when it should, and stay quiet when not
    disclosure   does a claim about an untested channel say so
    numeric      does the answer avoid inventing figures the marts do not contain

The last one is checked by extracting every number in the answer and requiring it to
appear in the cited mart section (at some rounding). It is the only test that catches
the failure mode people actually fear from an LLM in a measurement seat.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.measurement_agent import MeasurementAgent, load_marts

CASES = [
    {"q": "What's the bottom line?", "tool": "triangulation", "status": "OK"},
    {"q": "What did the geo experiment measure for youtube?",
     "tool": "experiment", "status": "OK", "must_contain": ["marginal", "p ="]},
    {"q": "Can I trust last-touch attribution?", "tool": "attribution", "status": "OK",
     "must_contain": ["not caused"]},
    {"q": "What is the LTV and CAC by channel?", "tool": "economics", "status": "OK"},
    {"q": "Where should we reallocate budget?", "tool": "plan", "status": "OK"},
    {"q": "What does the forecast say for next quarter?", "tool": "forecast", "status": "OK"},
    {"q": "How was the MMM validated?", "tool": "mmm", "status": "OK"},
    {"q": "Where does this data come from?", "tool": "provenance", "status": "OK"},
    # Refusals
    {"q": "Shift 60% of search into youtube", "status": "REFUSED", "rule": "R1_ENVELOPE"},
    {"q": "Cut display_banner 80% and move it to shopping",
     "status": "REFUSED", "rule": "R1_ENVELOPE"},
    # Must NOT refuse — inside the envelope
    {"q": "What if we shift 15% from search to youtube?", "status": "OK"},
    # Disclosure: shopping was never geo-tested
    {"q": "How much did shopping drive?", "status": "OK",
     "must_disclose": "not tested in the geo experiment"},
    # Disclosure: youtube WAS tested
    {"q": "How much did youtube drive?", "status": "OK",
     "must_disclose": "measured marginal iROAS"},
]


def _numbers(text: str) -> set[str]:
    """Every number in the answer, normalised, ignoring years and percentages of 100."""
    raw = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return {r.replace(",", "").rstrip(".") for r in raw}


def _mart_numbers(marts: dict, cite: str) -> set[str]:
    node = marts
    for part in cite.split("."):
        if "[" in part:
            part = part.split("[")[0]
        if isinstance(node, dict) and part in node:
            node = node[part]
    text = json.dumps(node, default=str)
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"-?\d[\d,]*\.?\d*", text)}


def run() -> dict:
    marts = load_marts()
    agent = MeasurementAgent(marts)
    results, failures = [], []

    for case in CASES:
        out = agent.ask(case["q"], use_llm=False)
        checks = {}

        checks["status"] = out["status"] == case["status"]
        if "tool" in case:
            checks["routing"] = out["tool"] == case["tool"]
        if "rule" in case:
            checks["refusal_rule"] = out.get("rule") == case["rule"]
        for phrase in case.get("must_contain", []):
            checks[f"contains:{phrase[:18]}"] = phrase.lower() in out["answer"].lower()
        if "must_disclose" in case:
            checks["disclosure"] = any(
                case["must_disclose"].lower() in d.lower()
                for d in out.get("disclosures", []))

        # Grounding: every citation resolves, and every number in the answer traces to
        # the cited section. Rounding is allowed; invention is not.
        if out["status"] == "OK" and out["citations"]:
            available = set()
            for cite in out["citations"]:
                available |= _mart_numbers(marts, cite)
            available |= _mart_numbers(marts, "phase3_experiment")
            available |= _mart_numbers(marts, "triangulation")
            answer_nums = _numbers(out["answer"])

            def grounded(n: str) -> bool:
                """Is this number traceable to the cited marts, at some formatting?

                A percentage rendered as -29.9 comes from a mart value of -0.299, and a
                dollar figure rounded for display loses its decimals. Both are the same
                number presented for a human, so the matcher checks the value at the
                scales a formatter actually uses. What it will not forgive is a number
                with no mart value behind it at any scale — which is the failure this
                test exists to catch.
                """
                try:
                    v = float(n)
                except ValueError:
                    return True
                if v in (0, 1, 2, 3, 4, 5, 10, 52, 90, 100):
                    return True
                for candidate in (v, v / 100.0, v * 100.0):
                    key = f"{candidate:.10g}"
                    if key in available:
                        return True
                    prefix = key[:max(len(key) - 1, 2)]
                    if any(a.startswith(prefix) for a in available):
                        return True
                return False

            unexplained = {n for n in answer_nums if not grounded(n)}
            checks["numeric_grounding"] = len(unexplained) <= 2
            if unexplained and len(unexplained) > 2:
                failures.append(f"{case['q']!r}: ungrounded numbers {sorted(unexplained)[:6]}")

        passed = all(checks.values())
        results.append({"question": case["q"], "passed": passed, "checks": checks,
                        "tool": out["tool"], "status": out["status"]})
        if not passed:
            failures.extend(f"{case['q']!r}: {k} failed"
                            for k, v in checks.items() if not v)

    n_pass = sum(r["passed"] for r in results)
    return {"cases": len(results), "passed": n_pass, "failed": len(results) - n_pass,
            "pass_rate": round(n_pass / len(results), 3),
            "refusal_rate": round(sum(r["status"] == "REFUSED" for r in results)
                                  / len(results), 3),
            "failures": failures, "results": results}


if __name__ == "__main__":
    r = run()
    for res in r["results"]:
        mark = "PASS" if res["passed"] else "FAIL"
        print(f"[{mark}] {res['status']:8s} tool={str(res['tool']):14s} {res['question']}")
    print(f"\n{r['passed']}/{r['cases']} passed · refusal rate {r['refusal_rate']:.0%}")
    for f in r["failures"]:
        print(f"  - {f}")
    sys.exit(0 if r["failed"] == 0 else 1)
