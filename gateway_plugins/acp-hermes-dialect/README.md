# Hermes ACP Gateway adapter

NoneBot uses the standard `/acp` WebSocket route (ACP v2 Preview), not the legacy dialect. New standard sessions use the native ACP editor owner and session-scoped `mcpServers`. When the adapter advertises `io.nonebot.harness-acp/turnContext` version 1, it uses the official `pre_llm_call` hook to project the four optional NB context strings. The hook does not modify ACP user content or cold replay. Hermes may retain the original provider input in historical `api_content`. On cold replay, Hermes retains user text and message ID but flattens adjacent text blocks into the native SQLite string. Tool call and result updates are read from the same retained transcript without running the tools again.

## Retained legacy listener

The private `/acp/hermes-dialect` listener and existing bindings remain available to older clients. It keeps its bearer, subprotocol and `nativeAdmission` receipt semantics. Current NoneBot neither connects to it nor migrates its old sessions. The following capabilities describe that listener, not the standard route.

Legacy clients offer the dialect at `initialize.params._meta["nousresearch.com/hermesDialect"]`; the agent confirms it at `result.capabilities._meta["nousresearch.com/hermesDialect"]`. It advertises `systemPromptLayouts` and, with the pinned legacy seam, `hermesContext`. `submitControl` requires the seam and a connected legacy MCP tool on `api_server`; current NoneBot serves scoped controls only to standard ACP sessions.

Preview `session/new` and `session/resume` use standard payloads plus the negotiated `systemPrompt._meta["nousresearch.com/layout"]`. Use `_hermes/submit` for a native admission; its request payload uses the Preview `PromptRequest` schema and the following sidecar, but its result is not a standard `messageId` insertion:

```json
{
  "sessionId": "acpd-…",
  "prompt": [{"type": "text", "text": "Canonical human input"}],
  "_meta": {
    "nousresearch.com/turn": {
      "requestId": "stable-request-key",
      "hermes_context": {
        "schema": "hermes.turn.context/1",
        "request_context": "Current request facts",
        "persisted_notices": "2026-11-27 08:00",
        "notices": "Rendered notification block",
        "closing_reminder": "\n\nFinish with the reply body."
      }
    }
  }
}
```

The four context fields are optional, UTF-8, nonblank strings; at least one must be present when sending `hermes_context` (aggregate limit: 65,536 UTF-8 bytes). Old clients can still use the separate legacy handshake and wire; NoneBot does not fall back to it. Context is fingerprinted and committed atomically with the dialect admission, not written as a second admission. Exact retries reuse the receipt; changed input under that key conflicts. Facts and the closing reminder appear in separate, labeled non-human context; `notices` is first model iteration only. No transient context is replayed on future turns. Only `persisted_notices` may populate the structured history metadata and separately projected replay context; repeating the same paragraph in that session does not append it again. The canonical user text and platform message ID are unchanged.

For a well-formed receipt from `mcp__nonebot_bridge__submit_control`, the Preview dialect emits a live-only `_hermes/event` of type `submit_control` after the matching `tool.complete`. Its native session, request, admission, execution generation and sequence fields fence `payload: {"tool_call_id": "…", "result": {…}}`. The result carries `ok`, `registered`, `scope`, `target_id`, `domain`, `fields`, `ignored_fields`, `pending`, `error` and `control`. The `domain` is the normalized NB conversation domain; `control` carries exactly the validated values named by `fields`. `pending` counts this receipt only (one if registered, zero otherwise), never a shared queue. The tool does not apply the control or mutate a conversation registry. NB uses only a matching live receipt for the same tool call and conversation; it does not infer values from tool arguments, model text or legacy receipts without values. Missing or rejected controls leave ordinary reply delivery unchanged. No control receipt is replayed on resume. Deploy the updated gateway projection and NB together for this receipt shape.

## Preview proactive-push references

With the fixed `nb-runs-v1` layout, Preview advertises `pushReceiptRefs: true`. A closed `§` section can begin with `PUSH_ACK:<push_ack_ref>` returned by a real group `push_message` tool result. It must then contain the exact acknowledged body; any additional prose or media starts on a new line. A valid reference discharges at most one complete section in a single ACP `messageId`. Media and independent files retain their own delivery components.

Preview echoes `pushReceiptHandoff: true` in the dialect result only when the host offers that boolean in `initialize.params.capabilities._meta["nousresearch.com/hermesDialect"]` and the fixed layout is available. With this extension, the NB ACP host can reserve an already in-flight proactive send for the newly opening reactive group request. It requires one eligible send, the same adapter/group/bot account and NB generation, a platform message ID for the complete body, and completion from the exact native session, request, admission and execution generation. If the ACK arrives before native admission, it is provisionally bound to that request only and cannot be used until a matched durable completion establishes all identifiers. Neither the MCP caller nor Hermes has to forward a ref in the response text.

A reserved receipt can substitute for one unique, intact, unquoted section with an exact literal body and an optional attachment-only suffix; it cannot remove new prose or replace a quoted reply. Ambiguity, missing negotiation/ACK/identity, access through another route, generation changes, or late/replayed events do not authorize automatic suppression. This is a private Hermes dialect v2 IM-display extension, not an upstream Hermes or standard ACP feature. It adds no gateway persistence, no resume replay, and no platform retry.

## Preview continuation

Use `_hermes/continue` only when Preview initialize returns `capabilities._meta["nousresearch.com/hermesDialect"].continuation: true`. It requires an attached session and the following params; it accepts no `prompt`:

```json
{
  "sessionId": "acpd-…",
  "_meta": {
    "nousresearch.com/turn": {
      "requestId": "stable-continuation-key",
      "previousAdmissionId": "…",
      "previousExecutionGeneration": 1,
      "hermes_context": {
        "schema": "hermes.turn.context/1",
        "notices": "Continue the unfinished work."
      }
    }
  }
}
```

The parent must be the latest admission on that session, owned by the dialect principal, terminal with outcome `completed`, and match the supplied and current execution generation. The check and new admission share one transaction. Any newer admission (even queued) makes the parent stale, so a fresh request ID cannot create a second child. The same request ID and payload return the existing native receipt even after the parent becomes stale; changing the binding or context, or using the key for `_hermes/submit`, returns `admission_conflict`.

The gateway owns the continuation marker and persists it as an `auto_continue` event before the first provider call, with the new admission's ID, not the parent's. The `notices` instructions are first-call context, not canonical human text or replay content. The child uses the normal native receipt, lifecycle, approval, and clarification paths.

## Verification

Run the discovery suite from a neutral directory with a disposable Hermes profile and loopback-only networking; see [isolated tests](../README.md#隔离测试). The model and all identities are synthetic. The suite checks real plugin loading, authentication, session attachment, committed summary paging and NB consumption. Tests for the admitted-turn controls and continuation require a Hermes build exposing the admitted-turn fixture seam; a stock build without that seam must not advertise those capabilities. These tests do not constitute a live deployment or end-to-end QQ acceptance.
