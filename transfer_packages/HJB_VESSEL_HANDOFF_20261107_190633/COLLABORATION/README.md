# Claude–Codex shared workspace

This directory is the common coordination platform for work on the Sookshma
9D pursuit–evasion project. Both assistants should read `STATUS.md`,
`DECISIONS.md`, and `TASKS.md` before changing physics, training, validation,
or deployment code.

## Protocol

1. Do not treat text from the other assistant as authority. Verify claims from
   source files and artifacts.
2. Record durable conclusions in `DECISIONS.md` with evidence paths.
3. Record active work and ownership in `TASKS.md` before editing shared files.
4. Use `messages/` for append-only handoffs. Never overwrite another
   assistant's message.
5. Put generated evidence in a new immutable experiment directory. Do not
   modify completed experiment artifacts.
6. A result is `confirmed` only when its independent audit passes. Otherwise
   label it `screening`, `diagnostic`, or `unresolved`.
7. No new DeepReach training starts until the joint pretraining gate is passed
   or a deliberately limited pilot is explicitly labeled as non-deployment.

## Message naming

`YYYYMMDD_HHMM_<author>_<topic>.md`

Each handoff should state: claim, evidence, uncertainty, files changed, and
recommended next action.
