# 0003: Privacy-first inference seam and CPU/CUDA Nix outputs

Wingsuit isolates all model providers behind `InferenceBackend`
and `VoiceInput`, starts V1 with the paid Gemini API
(Live WebSocket + Computer Use)
alongside local CPU/CUDA voice transcription, and enforces stateless,
RAM-only media handling on the client.
In Nix, `packages.<system>.default` stays CPU-only and 100% free
while GPU acceleration is exposed via `packages.<system>.wingsuit-cuda`.

## Considered options

- **Codex CLI OAuth token reuse**:
  scraping `~/.codex/auth.json` to call unofficial endpoints is unsanctioned
  and fragile.
  OpenAI's official `codex app-server` is a coding-workspace harness rather than
  a sub-second visual computer-use protocol, so it remains an optional future
  delegated worker rather than the primary visual loop.
- **Stateful cloud threads / Files API**: server-side persistence
  (`store: true`, Gemini Files API 48 h storage, `previous_response_id`)
  increases data retention exposure
  and breaks under enterprise Zero Data Retention (ZDR).
  Rejected in favor of inline RAM-only streaming, `store: false`,
  and local turn history.
- **CUDA enabled in `packages.<system>.default`**:
  forces GitHub Actions and CPU-only hosts to fetch/build unfree CUDA toolkits
  on every Gate run.
  Rejected in favor of a separate `wingsuit-cuda` package output
  and Cargo `cuda` feature using `ort`'s `load-dynamic` mode.

## Consequences

- Paid Google AI Studio and OpenAI API tiers do not train on customer data,
  but retain short-term abuse-monitoring logs unless run on enterprise ZDR
  (Vertex AI with invoiced billing and disabled 24 h caching, or OpenAI ZDR).
  True zero-external-retention is supported via the same `InferenceBackend` seam
  using local inference servers (`llama.cpp` / vLLM) and local ONNX ASR.
- Client-side privacy controls
  (RAM-only media buffers, session-only frame transmission,
  compositor `block-out-from "screencast"` rules,
  and instant privacy pause) apply uniformly across every provider.
