# Qwen4-35B-A3B inside real Claude Code (M4 Pro, December 2026)

The same test as [claude-code-m5max.md](claude-code-m5max.md), run on Qwen4-35B-A3B (released 2026-12-03): the
same 10 Aider polyglot Python tasks, test-blind, 15 minutes each, graded by the withheld tests, plus the 4-tool MCP
task. **It is the first local model here that is clearly ahead:** 107 of 181 tests (59%) against 39% for the
November leader, in less than half the time, on slower hardware.

## Setup

- Model: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (mixed 4-bit, MTP head) on [oMLX](https://github.com/jundot/omlx)
  0.8.6rc1, behind an Anthropic `/v1/messages` endpoint. N-gram embedding table on SSD
  (`qwen4_ple_ssd_offload`, ~21 GB resident), MTP on, 6 GB RAM prefix cache.
- Hardware: M4 Pro Mac mini, 64 GB (48 GB Metal cap). November ran on an M5 Max.
- Harness: Claude Code 2.1.326 on another machine on the network
  ([`run_cap.py --server`](../scripts/run_cap.py)). Claude Code requested thinking on every turn.
- Raw rows: [`../results/claude-code-qwen4-m4pro.jsonl`](../results/claude-code-qwen4-m4pro.jsonl).

## Results

| Model and setting | Tests (of 181) | Tasks | Timeouts | Total time | MCP task |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B oQ4e, MTP (M4 Pro)** | **107 (59%)** | **3/10** | 1 | **49 min** | pass (192 s)* |
| Qwen3.8-27B 4-bit, defaults (M5 Max) | 71 (39%) | 3/10 | 4 | 114 min | pass |
| Qwen3.8-27B `--effort low` | 64 | 2/9 | 4 | 99 min | pass |
| Qwen3.8-27B `--effort medium`, no web | 59 | 2/10 | 3 | 118 min | pass |
| Qwen3.8-27B without global CLAUDE.md | 55 | 1/10 | 4 | 116 min | fail |
| Qwen3-Coder-30B-A3B 4-bit DWQ | 54 | 2/10 | 6 | 116 min | pass |
| Qwen3.8-27B with coding guidance prompt | 53 | 2/10 | 6 | 125 min | pass |
| Gemma 4 26B-A4B 4-bit | 39 | 0/10 | 2 | 80 min | pass |
| Flint 40B-A2.5B 4-bit | 33 | 0/10 | 1 | 42 min | fail |

\* With the default `CLAUDE_CODE_AUTO_COMPACT_WINDOW=70000` the MCP task failed: this machine's MCP set makes the
starting prompt ~72K tokens, above the window, so Claude Code compacted in a loop ("Autocompact is thrashing").
At 120000 (`--compact-window`) it passed on the first try. That is a harness setting, not the model.

Per task: `forth` passed all 54 tests (it failed all 54 in every November run), `bottle-song` 7/7, `connect` 10/10
(code finished, the session then ran into the 15-minute cap). The losses are mostly interface or format slips the
model did not test for and then reported as done: `dominoes` returned a bool where the tests want the chain (0/13),
`dot-dsl` 0/12, `food-chain` 0/10, `beer-song` 0/8, `book-store` 1/20. Overclaiming success is the same failure
November saw in Qwen3.8.

## Speed

Decode on the M4 Pro: about 85 tok/s for prose, 95-110 on short answers with MTP, 60-67 without. Reading a prompt:
8K in 22 s, 32K in 81 s. With a RAM prefix cache a repeated 20K-token prompt answers in 0.5 s (48 s cold); without one
(hot cache 0, small SSD cache) every Claude Code turn re-read the whole prompt.

On a 36 GB M5 Max laptop with other apps open the whole model does not fit; oMLX's MoE expert offload with a quarter
of the experts resident brings it to 8.4 GB at 30 tok/s, and Claude Code's first ~70K-token prompt takes ~95 s, then a
few seconds per step.

## Caveats

- One run. November showed one task either way is run-to-run noise; the 36-test gap is not.
- Different hardware from November (slower, but more memory), and a larger MCP set on the harness machine.
- Memory: reading a ~72K-token prompt needs several GB on top of the weights. Next to another ~18 GB model under the
  same 48 GB Metal cap it caused Metal OOMs, so it was run alone.
