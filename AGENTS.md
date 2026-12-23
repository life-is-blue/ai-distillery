# ai-distillery

Collect personal AI tool logs → readable audit trail → daily report → WeCom push → user mental model → methodology Genes.

## Quick Start

```bash
# Single session conversion
python3 ai_log_converter.py input.jsonl output.md

# Batch harvest all tools (idempotent)
make harvest

# Daily report
python3 ai_report.py report --date 2026-04-03

# Push latest report to WeCom group
python3 ai_report.py push

# Update mental model
python3 ai_report.py soul

# Create a methodology Gene
scripts/extract-gene.sh plan-before-act
```

## Converter Flags

```
-f FORMAT          Force: claude | gemini | codebuddy | codex | cursor | agy (default: auto-detect)
-t TYPE            Output: md | txt | jsonl (default: md)
--role ROLE        Filter: user | assistant | all (default: all)
--no-thoughts      Strip reasoning/thinking blocks
--slop             Show Slop Score per message
--project          Print the inferred project dir and exit (codex: session_meta cwd; agy: run_command Cwd; 'default' when no hint)
```

## Makefile Targets

| Target | What it does |
|--------|-------------|
| `make harvest` | Convert sessions from ~/.gemini (Gemini/Agy), ~/.claude-internal, ~/.tclaude, ~/.codebuddy, ~/.codex, ~/.cursor → ai-memory/. All tools land in `ai-memory/<tool>/<project>/<session>`; codex project from session_meta cwd, agy from run_command Cwd, `default` when no hint |
| `make migrate-flat-sessions` | One-time: git mv legacy flat `codex/default/`, `agy/default/` sessions into project dirs (probed from local sources; commit via sync-memory). Run once per machine after upgrading, then `make sync-memory` |
| `make pull-memory` | Rebase-pull ai-memory; refuses if it has tracked local changes (sync first) |
| `make collector` | Collector role: pull-memory → harvest → sync-memory. Raw logs only, no LLM. Any failed stage posts a WeCom alert |
| `make leader` | Leader role: collector steps + full distillation chain. Exactly one machine runs this. Any failed stage posts a WeCom alert (override log path via `CRON_LOG`) |
| `make report` | Generate yesterday's daily report |
| `make push` | Push latest report to WeCom webhook |
| `make soul` | Full-context SOUL.md observation extraction (4 categories: Identity/Preferences/Patterns/Context) |
| `make dream` | Consolidate SOUL.md + MEMORY.md: structured ID-based LLM dedup (candidate-pool remove/merge decisions) + regenerate AGENTS.md |
| `make distill` | Distill SOUL.md + LESSONS.md → MEMORY.md rules (structured diff, ≥7 entries threshold) |
| `make lessons` | Extract lessons learned → LESSONS.md (5 types: trap/toolchain/arch/correction/method) |
| `make gene-health` | Compute Gene freshness, rebuild registry, output health report |
| `make daily` | Generate daily health report (9 sections, pure mechanical, no LLM) |
| `make weekly` | Weekly report for the last finished Mon–Sun week: knowledge delta (SOUL/MEMORY/LESSONS) as the main body + LLM highlights/next-week suggestions; stats are an appendix (per-project work detail stays in the dailies). Pushes to WeCom when configured. Leader runs it automatically on Mondays |
| `make interventions` | Mine user intervention points → autonomy baseline (mechanical; not in cron) |
| `make sync-memory` | Commit and push ai-memory/ to ai-memory remote |
| `make setup` | New machine deployment: check Python, create .env, verify imports, install cron |
| `make backfill-soul` | Rerun soul extraction on top 8 historical dates (for pk accumulation) |
| `make test` | Run test suite |
| `make scan-secrets` | Scan staged files for plaintext credentials (reports pattern names only) |
| `make install-cron` | Install cron for one role: `CRON_ROLE=leader` (default, 08:47) or `collector` (07:47). Auto-resolves codex/python3/git/make paths into the cron PATH; override time via `CRON_HOUR`/`CRON_MINUTE` |
| `make uninstall-cron` | Remove cron job |

## Architecture

```
ai-distillery/                       ai-memory/ (= ai-memory repo clone)
├── ai_report.py     (pipeline)     ├── MEMORY.md        (rules)
├── ai_engine.py     (LLM backend)  ├── LESSONS.md       (lessons)
├── ai_prompts.py    (prompts)      ├── SOUL.md          (observations)
├── ai_log_converter.py (converter) ├── genes/          (methodology genes)
├── Makefile         (automation)   ├── reports/         (daily reports)
├── scripts/                        ├── claude/gemini/agy/ (raw session data)
│   └── extract-gene.sh             └── .git/ → (private remote)
└── .agents/skills/
    └── self-improving/SKILL.md
```

Three files split by change-axis: engine (low freq) / prompts (mid freq) / pipeline (high freq).
ai-memory/ IS the ai-memory repository — all cmd_* write directly, sync-memory commits and pushes.
`ai-memory/.gitignore` keeps raw session dirs local-only; only derived knowledge (SOUL/MEMORY/LESSONS/AGENTS/reports/genes/knowledge) is tracked and synced.

## Multi-machine roles

Raw logs are written by many, derived knowledge by exactly one:

- **collector** (any number of machines) — `pull-memory → harvest → sync-memory`. Each machine only
  contributes uniquely-named raw session files, so concurrent writes never collide. No LLM needed.
- **leader** (exactly one machine) — collector steps, then the full chain
  (`report → push → soul → dream → lessons → distill → gene-health → daily`, plus `weekly` on Mondays)
  and a final sync. Independently completed stages still sync even if a later stage fails.

Any failing stage posts a WeCom alert (stage, host, log tail) and still exits non-zero: a silent
`pull-memory` failure once stalled the whole chain for 3 days with no visible signal.

Running two leaders would make them fight over the same derived files (SOUL/MEMORY/LESSONS/AGENTS).
`sync-memory` retries a rebase when the remote advanced, which covers concurrent collectors.

### Upgrading to per-project codex/agy storage (one-time, per machine)

Legacy harvest flattened codex/agy sessions into `codex/default/` and `agy/default/`.
Each machine that has ever harvested must run, once, after pulling this repo:

```bash
make pull-memory          # receive the other machines' renames first
make migrate-flat-sessions  # git mv local-source sessions into project dirs
make sync-memory          # push the renames
```

Sessions whose source files only exist on another machine stay in `default/` until
that machine runs the same sequence; the repos converge via git renames.

## ai_report.py

Twelve subcommands. Config via `.env` (auto-loaded):

```bash
# .env
LLM_API_KEY=xxx
LLM_BASE_URL=http://...          # optional
LLM_MODEL_NAME=glm-5             # optional
LLM_ENGINE=http                  # optional: http (default, content stays on LLM_BASE_URL) | codex (opt-in, routes content through Codex backend)
WECOM_WEBHOOK_URL=https://...    # optional, for push
```

- `report [--date YYYY-MM-DD]` — daily work report with precise stats → `ai-memory/reports/{date}.md`
- `push [--logs DIR]` — post latest report to WeCom group (silent if no webhook)
- `soul [--date YYYY-MM-DD] [--since YYYY-MM-DD]` — full-context observation extraction to SOUL.md (4 categories: Identity/Preferences/Patterns/Context, quality-gated + entry-level grounding)
- `dream [--soul FILE] [--memory FILE]` — consolidate SOUL.md + MEMORY.md via structured ID-based LLM dedup (per-section/layer candidate pool → remove/merge JSON decisions, never a whole-file rewrite), regenerate AGENTS.md from the result
- `distill [--force] [--soul FILE] [--memory FILE] [--lessons FILE]` — distill SOUL.md + LESSONS.md → MEMORY.md rules (structured diff, Gene promotion suggestions)
- `lessons [--date YYYY-MM-DD] [--lessons FILE]` — extract lessons learned → LESSONS.md (错题本: 坑/因/法 + area tags)
- `gene-health [--genes-dir DIR]` — compute Gene freshness (decay model), rebuild registry.json, output health report
- `daily [--date YYYY-MM-DD] [--strict]` — daily health report: knowledge summary, promotion candidates, duplicate detection, rule freshness, pipeline health (no LLM). `--strict` exits 1 if any open findings remain (CI/local enforcement); default stays soft for the cron chain
- `weekly [--date YYYY-MM-DD]` — weekly report for the last finished Mon–Sun week. Main body is the SOUL/MEMORY/LESSONS knowledge delta (the only content no other artifact carries); the LLM adds 本周要点 + 下周建议 from the week's dailies (no per-project recap — that stays in the dailies); stats tables are an appendix → `reports/YYYY/MM/weekly-{start}.md`, pushed to WeCom when configured; empty weeks skip the push
- `interventions [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--tool NAME] [--samples N] [--json-only]` — mine where the user takes over from the agent → autonomy baseline. Emits `reports/YYYY/MM/interventions-{range}.json` as SSOT plus a rendered `.md`. Mechanical, no LLM. Per-tool hard markers only (cursor/gemini uncovered — reported as such, never as zero interventions); rates are reported per tool because a single global number is dominated by tool mix
- `sync-memory [--logs DIR]` — commit and push ai-memory/ to ai-memory remote
- `alert --stage NAME [--log FILE]` — post a pipeline-failure notice (stage, host, time, log tail) to WeCom. Called by the Makefile when a leader/collector stage fails; always exits 0 so it never masks the original failure

## Taste Rules

1. Minimal dependencies — stdlib preferred, vendored stdlib-only modules OK when change-axes diverge
2. Streaming — never `json.load()` a JSONL
3. Silent on success — errors to stderr
4. Idempotent — every script safe to run twice
5. Structure matches change-axes — split files when they evolve at different speeds (engine vs prompts vs pipeline)
