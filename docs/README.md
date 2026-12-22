# Docs

Specialized docs for the local-LLM-stack benchmark. The narrative writeup lives on
the [tela blog](https://tela.cagdas.io/spaces/10/pages/229/benchmarking-a-whole-local-llm-stack-on-an-m4-pro-and); this is the detailed-data + methods home it links to.

## Pages
- **[choosing.md](choosing.md)** — *pick X if…* — pros/cons per component +
  scenario-based stack picks. Start here if you just want a recommendation.
- **[methodology.md](methodology.md)** — the four-layer design, scenarios, grading,
  and the verified-config gate.
- **[pitfalls.md](pitfalls.md)** — *the most useful page.* The fairness traps that
  silently corrupt local-LLM benchmarks, the ones we fell into, and how each was
  caught and fixed. If you only read one page, read this.
- **[reproduce.md](reproduce.md)** — run it on your own Apple Silicon box.
- **[claude-code-m5max.md](claude-code-m5max.md)**: November 2026 follow-up, local models inside real
  Claude Code on a 36 GB M5 Max: standings, where the time goes, the cache settings that matter.
- **[claude-code-qwen4.md](claude-code-qwen4.md)**: December 2026, Qwen4-35B-A3B in the same test: 59% of hidden
  tests against November's best 39%, in less than half the time, plus the memory settings it needs.
- **[claude-code-glimmer.md](claude-code-glimmer.md)**: December 2026, Muse Glimmer 1.5 30B (dense), stopped
  early: right on every probe, but ~117 tok/s prompt reading makes each Claude Code step several times slower.
- Per-layer detail lives in [`../FINDINGS.md`](../FINDINGS.md) (results),
  [`../CONFIG.md`](../CONFIG.md) (the config ledger), and [`../FIXES.md`](../FIXES.md)
  (audit findings + fix status).

## Raw data
- [`../results/runs.jsonl`](../results/runs.jsonl) — one JSON object per measurement
  (engine/model/harness, scenario, metrics, **the exact config used**, evidence).
- [`../results/l1_evals/`](../results/l1_evals/) — per-model eval detail + saved
  generations (so coding-score independence is auditable).

## The contract (why this is different)
From [`../PLAN.md`](../PLAN.md): **breadth is the point — no contender is dropped;**
each is configured to its best and **verified with evidence** (a log line, a probe);
a contender that "doesn't work" is fixed or proven a wall, never silently cut; only
*depth* (task counts, repeats) is economized. Nothing counts as a result until its
config is verified and the number passes an anchor check (matches physics or a
published value).
