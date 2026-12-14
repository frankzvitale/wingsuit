# Domain docs

This repo uses a single-context layout:
[GLOSSARY.md](../../GLOSSARY.md) at the repo root and `docs/adr/`
for architecture decision records.

## Before exploring

- Read root [GLOSSARY.md](../../GLOSSARY.md) when planning or naming new types.
- Read ADRs in `docs/adr/` that touch the subsystem you are editing.

## Use the glossary's vocabulary

Use glossary terms consistently in Rust types, module names, issue titles,
commit messages, and tests.
If a needed concept is missing or conflicts with an existing term,
update `GLOSSARY.md` via the `domain-modeling` skill rather than inventing
synonyms.

## Flag ADR conflicts

If a change contradicts an accepted ADR,
record the reason and supersede the ADR explicitly instead of silently drifting
from it.
