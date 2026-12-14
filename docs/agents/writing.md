# Repository writing guide

Apply this guide to first-party Markdown, agent instructions, comments,
and docstrings that you create or revise.

## Reader and purpose

Add prose to answer a concrete reader question or correct inaccurate guidance.
A code change alone does not require a documentation edit.
Explain repository-specific contracts, invariants, and operational traps;
link to external specs rather than restating them.

## Language and accuracy

Use **ASD-STE100-style English**: short, direct sentences, concrete words,
explicit subjects, and consistent [GLOSSARY.md](../../GLOSSARY.md) terms.
Preserve technical names, literal code, directives, and necessary qualifiers.

## Documents and navigation

- Keep each maintained meaning in one authoritative home
  and link instead of copying.
- Leave facts discoverable from code or `devenv.nix` out of prose
  unless a reader task needs them in the guide.
- Keep root `README.md` as a short human entrypoint,
  `AGENTS.md` focused on guardrails and conditional pointers,
  and raw research on `research/*` branches rather than `master`.

## Comments and docstrings

Write interface docstrings on public traits, types,
and non-obvious invariants to state caller contracts
(preconditions, units, guarantees, side effects).
Add implementation comments only for non-obvious rationale ("why", not "how").
Remove narration that merely repeats the code or signature.

## Agent instructions

When creating or revising `AGENTS.md`, `CODING_STANDARDS.md`,
or guides under `docs/agents/`, load and follow the `writing-for-agents` skill.

Place each new rule where it pays the lowest context cost for its rework risk:

| Rule type | Home | Why |
| --- | --- | --- |
| Mechanical or syntactic | `devenv.nix` hook or Clippy lint | Fails deterministically with zero context cost. |
| High rework cost, applies broadly | 1-2 lines in `AGENTS.md` | Prevents building the wrong shape upfront. |
| High rework cost, branch-specific | `docs/agents/<topic>.md` + pointer in `AGENTS.md` | Loads before coding, only when that branch fires. |
| Low rework cost or judgement call | `CODING_STANDARDS.md` | Zero implementer context cost; caught in review. |
