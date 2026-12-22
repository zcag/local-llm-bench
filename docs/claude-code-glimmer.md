# Muse Glimmer 1.5 30B inside real Claude Code (M4 Pro, December 2026, stopped early)

Meta's Muse Glimmer 1.5 (released 2026-12-10, Apache 2.0) is a 30B dense multimodal model whose published
agent and coding scores are well ahead of Qwen4-35B-A3B's (Terminal-Bench 34.9 vs 21.2, DeepSWE 74.1 vs 63.0).
It got the same test as [claude-code-qwen4.md](claude-code-qwen4.md) on the same machine. **The run was
stopped after the MCP task:** prompt reading at ~117 tok/s makes each Claude Code step several times slower
than Qwen4, so the coding score was not going to change the verdict.

## Setup

- Model: `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` (20.6 GB on disk, 22.45 GB resident) with Meta's DFlash2
  drafter `meta-models/Muse-Glimmer-1.5-30B-assistant` (quantized to 4 bits at load), vision encoder skipped,
  on [oMLX](https://github.com/jundot/omlx) 0.8.8 (0.8.6rc1 lacks the Glimmer fixes), 6 GB RAM prefix cache.
- `reasoning_effort: high` (the template's levels are low/medium/high/xhigh, default xhigh).
- Hardware and harness as for Qwen4: M4 Pro Mac mini, 64 GB (48 GB Metal cap), Claude Code 2.1.326 on another
  machine, `run_cap.py --server --compact-window 120000`.
- Raw rows: [`../results/claude-code-glimmer-m4pro.jsonl`](../results/claude-code-glimmer-m4pro.jsonl).

## Results

| | Glimmer 1.5 30B oQ4e + DFlash2 | Qwen4-35B-A3B oQ4e + MTP |
|---|---|---|
| MCP task (4 tools) | pass, 835 s | pass, 192 s |
| Coding tasks | not run (stopped) | 107/181 tests, 3/10 tasks, 49 min |
| Prompt reading | ~117 tok/s (69,632 tokens in ~594 s) | 8K in 22 s, 32K in 81 s |
| Decode, plain answers | 17-21 tok/s | 70-77 tok/s |
| Decode, reasoning or code | 30-40 tok/s (drafter accepts 84-89%) | 70-77 tok/s |

Claude Code's opening prompt with the MCP set was 85,410 tokens. Reading it took longer than Claude Code's
10-minute request timeout, so the first request was aborted at 69,632 tokens and retried; the retry restored
those tokens from the prefix cache, and every later turn hit the cache (85,408 tokens cached on turn two).
While a long prompt is read, every other request to the server waits: tiny requests waited up to 600 s.

## Short probes (same prompts, temperature 0)

Glimmer answered all eight correctly. Against Qwen4 on the same prompts: its bracket-matching function was right
where Qwen4's pushed every non-bracket character onto the stack, its two-sentence Turkish answer was clean where
Qwen4's leaked planning text and an English word, and its tool call was right but took 13.5 s of reasoning
(Qwen4: 0.4 s).

## Serving notes

- The chat template always reasons first; there is no thinking-off switch. Clients asking for 4 or 8 tokens get
  `finish_reason=length` and no answer. Prefilling the generation prompt with
  `<|start|>assistant to=user<|message|>` when a request asks for neither thinking nor tools makes it answer
  directly (the probes above ran that way), while Claude Code, which asks for thinking, still gets full reasoning.
- It does not fit beside another ~20 GB model under a 48 GB Metal cap.

## Verdict

Stronger per answer than Qwen4, but on this hardware a dense 30B reads prompts too slowly for Claude Code's
70-85K-token prompts. Worth retrying on a machine with much faster prompt processing, or if a sparse (MoE)
Glimmer appears.
