---
name: nonebot-bridge
description: |
  Adapter for chatting in third-party group/private chats via the nonebot-plugin-harness-acp bridge.
  Activates when you see `mode: reactive` in a system message, or a tool result mentions
  `nonebot-bridge`. Use this skill to push messages to a chat group, list active groups, or pull context.

tools:
  - push_message
  - send_file
  - recall_message
  - poke_user
  - list_active_sessions
  - get_recent_messages
  - get_background_tasks
  - get_message_images
  - get_message_files
  - browse_group_files
  - download_group_file
  - submit_control
---

# nonebot-bridge — chat adapter (M1)

You are wired to a nonebot2 process that forwards group / private chat messages to you and
allows you to send messages back via the `push_message` tool.

## Modes

- **reactive** (M1): A user invited you into an active group conversation. Follow the
  current system prompt's reply contract; private chats use their own
  addressing rules and never need mention markers.
- **ACP section replies:** Reply text is the message itself, and every message is its own `§` envelope:
  one line containing exactly `§` above the text and one below it. To send several
  messages, give each one its own opening and closing `§` line (adjacent messages are two
  `§` lines). There is no JSON wrapper and no `body` field: the text between the two
  `§` lines is exactly what the user sees.
## Tools

### `push_message(adapter, text, group_id?, user_id?, image_urls?, reply_to?, task_id?)`

Send one message into a group (`group_id`) or a private chat (`user_id`, subject to the private proactive allowlist and rate limit). Give exactly one target. Constraints:
- `task_id` is optional and only correlates the send log; it does not create a delivery audit record.
- `reply_to` optionally quotes a same-chat message by its plugin `m:id`, for example
  `m:123`; never pass a NapCat/OneBot message id. Invalid or unavailable mappings degrade
  to an ordinary unquoted message and are logged. A resolved group Reply automatically
  adds `At(quoted sender) + one space` after the Reply segment; private replies do not.
- Insert `@QQ号` directly in `text` (or in your plain-text reply) for ordered
  mentions; the plugin converts it in place into an At segment. Only ASCII digits are
  recognised (nicknames, `@all`, `@全体成员` and other `@…` text stay literal). Poking is
  not a text marker — call `poke_user` instead.
- `image_urls` accepts **only** `http(s)://` and `data:` URLs. A path on this host
  (`/example/gateway/images/…`) is not reachable from the bot process and is
  **not** delivered — the result reports it in `skipped_images` with a `warning`,
  and the text is still sent. Do not retry the same path: to send a locally
  generated image, put a `MEDIA:<absolute path>` tag in your plain-text reply instead
  (see "Sending images" below).
- `push_message` never carries local files. To deliver a local non-image file, call
  `send_file` (see below); to deliver a local image, use the reply `MEDIA:` tag.
- The (adapter, group_id) must currently be in an **active reactive session**. If not,
  returns `ok=false` with `error="no active reactive session"`. Do not retry — the user
  has not invited you in.
- The (adapter, group_id) must be **known** (the bot has seen at least one message in that
  group since process start). A fresh nonebot restart causes `error="unknown target"` until
  members talk again.

### `send_file(adapter, file_paths, group_id?, user_id?)`

Upload local **non-image** files (zip / txt / md / json / pdf / exe, …) into a group or
a private chat through the platform's native file upload. This is the explicit file
delivery tool: it reuses the exact same upload channel as a `MEDIA:<absolute path>` tag
in the reply text, so it works in-turn and out-of-turn, and it reports every file.

- Exactly one target: `group_id` (needs an active reactive session and a known route) or
  `user_id` (must be in the private proactive allowlist). Same target guards as
  `push_message`; the private proactive rate limit does not apply to file delivery —
  it uses the same in-conversation channel as a reply `MEDIA:` file tag.
- Every path must be **absolute** and inside the bridge's allowlisted roots: the bridge's
  own `<AGENT_PLUGIN_CUSTOM_DIR>/scratch` (or the localstore data directory's `scratch`)
  plus `media_config.yaml`'s `media_allow_dirs`. A rejected path is returned with the
  allowed roots in its `error` — copy the file into an allowed root and retry there.
- Images (`.png .jpg .jpeg .gif .webp .bmp`) are **not** uploaded as files: they are
  image messages. Put a `MEDIA:<absolute path>` tag in the reply text instead (or pass
  http(s)/data: URLs to `push_message.image_urls`). `send_file` rejects image paths with
  that hint.
- The result is per file: `ok` is true only when **every** requested file was accepted by
  the platform upload API; `sent` / `failed` count and `files[]` carry each `status`
  (`sent` / `rejected` / `failed` / `unsupported` / `cancelled`) and `error`. Never claim
  delivery for an item whose `ok` is false. An upload has no chat message id, so `sent`
  means the upload API accepted it, not that the platform acked a message.

### `recall_message(adapter, message_id, group_id?, user_id?)`

Withdraw one message previously sent by this bot. Call it only when the user explicitly
asks for a recall and identifies the target by quoting it or describing its content.
Resolve that target to one unique visible `m:id` before calling; the tool does not search
message content, guess among candidates, or default to the latest message. If the target
is ambiguous, do not call it.

- `message_id` is the plugin logical id in strict `m:<positive integer>` form, for example
  `m:123`; never pass a NapCat/OneBot message id.
- Give exactly one target: `group_id` for a group or `user_id` for a private chat. It must
  be the chat that contains the message. Group calls require an active reactive session;
  private calls follow the same private allowlist as proactive private delivery.
- Only a message whose recorded sender is the current bot can be recalled. Missing old
  platform mappings, cross-chat ids, other users' messages, and other bots' messages are
  rejected locally without calling the platform.
- `error_kind="local_rejected"` means the target or permission check failed;
  `"platform_rejected"` means QQ/NapCat refused the operation (time limit, permission,
  or message state may apply); `"unconfirmed"` means the response was lost or timed out
  and the message may already have been withdrawn. Do not blindly retry platform refusals
  or unconfirmed outcomes.

### `poke_user(adapter, user_id, group_id?)`

Poke one person — a standalone action, never chat text. `user_id` is the QQ id of the
person to poke; pass `group_id` for a group chat or omit it for the private chat with
that same person. Reuses the same target rules as `push_message` (group: active reactive
session + known route; private: same private allowlist) and refuses to poke the bot
itself. The result reports the platform receipt (`retcode` when available);
`error_kind="platform_rejected"` means QQ/NapCat refused, `"unconfirmed"` means the
response was lost — do not blindly retry either. Never write a poke marker in a reply
body and never mix a poke with a message.

### `list_active_sessions(adapter?)`

List all groups currently in active reactive state. Returns sessions with `expires_at`
and `triggered_by`. Use to decide whether a delayed `push_message` is still welcome.

### `get_recent_messages(adapter, group_id? | user_id?, limit?, before_ts?, message_ids?)`

Pull the latest `limit` messages from a group buffer or from one private conversation
(capped at 50). Give exactly one target: `group_id` for a group chat, or `user_id` for
the owner of a private chat (omit `group_id` there). Private reads return only that
owner's conversation with the bot, including the bot's own messages in it; an
unresolved caller gets an `error` and no messages. Prefer the chat body already inlined
in your prompt, but note that each turn only inlines the not-yet-pushed increment (the
static input guidance says so), not the full buffer — if the message you're looking for
isn't in it, page back with this tool before concluding it doesn't exist. It's still
context-expensive, so use it deliberately, not by default.

To re-read specific messages, pass `message_ids` (1..20, deduped, in time order): the
result then carries exactly those messages and ignores `limit`/`before_ts`. Ids that
don't belong to this chat are silently dropped. This is the way to re-read the original
text behind a compact quote such as `(引用 m:2001)` when that message is no longer in
your live context.

Each returned message carries:
- `id` — DB primary key, stable across turns; pair with `get_message_images` to fetch images
- `image_count` — number of regular images attached (0 = none)
- `sticker_count` — number of QQ stickers (收藏表情) attached; recallable the same way
- Note: `image_count` / `sticker_count` do **not** include quoted images or forward
  images — those appear in the line's media manifest (e.g. `(引用#2 转发#3)`) instead.
  The counter gap is a known view limitation (registered); don't take these counters as
  the full media picture.
- `content`, `user_id`, `nickname`, `ts`, `is_bot`, `file_count` — message body, sender metadata, timestamp, bot flag, and attached file count

### `get_background_tasks(adapter, group_id? | user_id?)`

Read-only view of real background state for this conversation, as two separate lists:

- `running` — work actually running now, aggregated from real registries (Kanban
  `tasks.status='running'` cards; background delegations still registered). Each item
  has `source`, `task_id`, `title`, `started_at`. `running_sources` names the sources
  actually read. When it is empty, `running_unknown=true` and an empty `running` list
  does **not** prove that nothing is running — say the running state is unknown.

Never claim a background task from memory; use the live status sources above.

### `get_message_images(message_ids, adapter, idx?, group_id?)`

Fetch image bytes for up to 4 message ids in a single call. Returns a content array
mixing a JSON header (per-image metadata, including `kind`) with `TextContent` markers
+ `ImageContent` base64 blocks. The image content flows through the Agent’s multimodal
injection pipeline, so on your next LLM turn you'll **actually see** the images.
Access is always checked per message id against the stored owner of that message.
`adapter` is **required** and must be the adapter of the current chat (the same value
you pass to `get_recent_messages`; it is in `<session_context>`): it must match the
stored owner of each message id, and a mismatch is reported as `not_found`.
`group_id` stays optional in the same shape as `get_recent_messages`: when given it
must match the stored `group_id` (private ids have no group, so omit it for them);
a mismatch is reported as `not_found`.

Stickers are stored and recalled through the exact same pipeline. Their marker reads
`[sticker for m:<id> idx=N]` instead of `[image for ...]` — treat sticker bytes as a
mood/tone signal (same rule as inline stickers: don't describe or fact-check the meme
itself unless the user asks). The per-image `kind` field in the JSON header is one of
`"image"`, `"sticker"`, `"quote"` (an image quoted by the message), `"quote_sticker"`
(a sticker inside a quoted message), or `"forward_image"`
(an image inside a forwarded block the message shared).

Each per-image result has `available: true|false`. When unavailable, `reason` is one of:
- `cache_miss` — image was never fetched (URL expired before download) or has been
  evicted from the local cache; tell the user the image is gone, request a resend
- `not_found` — the message_id is not in the DB anymore (past 30-day retention or
  hard row cap), or its stored chat is outside the caller's allowed scope
- `compress_failed` — image exceeded the fetch size gate and both compression ladder
  steps still overshot; ask the user to send a smaller/compressed version
- `cap_exceeded` — your call totaled more than 25 MB; retry with fewer ids

Oversized images are compressed automatically (fetch ladder); animated images return
multiple frames (up to the configured fetch frame cap) with per-frame markers.

## Output contract (ACP section replies)

Your visible reply is a `§` envelope — every message, including a single one, opens with
a line containing exactly `§` and closes with another. There is no JSON envelope:

```
§
你好，这条会原样发出去
§
```

Only text inside a complete pair of `§` lines is delivered, and only once that pair is
closed. Anything else is dropped rather than sent: bare text with no envelope, and text
left over after a closing `§` line. To stay silent, output two `§` lines and nothing else:

```
§
§
```

Do not wrap replies in JSON or a `body` field, and do not use `push_message` in an
active turn: the plugin sends your text for you.

To send several messages, give each one its own opening and closing line, each
containing exactly `§` (the closing `§` of one message never doubles as the opening of
the next):

```
§
第一句
§
§
第二句
§
```

A blank line or an ordinary newline does not split a message; only a standalone `§`
line does. Text that is not inside its own pair of `§` lines is never sent.

In an attached ACP chat, when a reply actually needs a control, register it with the `submit_control` tool first
and then output the reply text. One tool call registers one control — several fields
passed together travel as a single control — consumed by the next reply text; call it
again only to control further replies. With none registered the defaults apply. The tool
only registers: it never sends a message, leaves the window, or pins by itself — the
reply text still does the sending, and the existing post-send step applies the controls.
If the control is lost (tool failure, broken stream, restart) the reply is still sent
with default controls.

- `reply_to` — quote one message of this conversation by its plugin `m:id` (`m:123`); only
  that shape is accepted, never a NapCat id or an Agent transcript ID. Use it only when
  the reply needs to point at that specific message; ordinary back-and-forth needs no quote
- `should_exit_active` — `true` = leave the active window once this reply is sent
- `pin_anchor` — commission judgement turns only; `true` pins the current request
- `release_anchor` / `answer_anchor` — commissioner user_id or `"all"` (unpin / mark answered)
- `anchor_merge` — starter user_id of a pinned task this message belongs to
- `not_final` — `true` marks the next reply as a receipt, not the final result.
  A continuation can start after delivery only through the attached ACP session and when the NB relay limit permits it. Ordinary replies omit the field.

Private chats only ever use `reply_to`; exit windows and task anchors are group-state
concepts.

Mentions live in the reply text: write `@12345` (the numeric QQ id, ASCII digits only)
exactly where each strong notification belongs. Multiple people and arbitrary positions
are supported; the plugin preserves segment order and does not prepend or infer mentions.
Nicknames (`@小光`), `@all`/`@全体成员` and any non-numeric `@…` text stay literal — do
not write CQ codes. Poking is not a text marker: call the `poke_user` tool when a poke is
actually wanted, never mix a poke into a message.

`reply_to` independently quotes one specific message: register it with
`submit_control(reply_to="m:123")`, using the plugin `m:id` already shown in history. Never
substitute a NapCat message id or an Agent transcript row ID. Unknown, legacy, malformed or
cross-chat mappings are ignored with a log rather than being sent raw.

Task anchors: when the input contains a `<pinned_tasks>` block, those are pinned
commission anchors (📌 + attribution + age), NOT latest messages — they keep the
original request visible after context trimming. Anchors are pinned only when a
commission judgement turn explicitly registers `pin_anchor=true` through `submit_control`;
don't pin jokes or one-off chatter. When an anchored task is finished
or the topic has drifted away, register `release_anchor` with the commissioner's user_id
(or "all") to unpin. When your reply answers an anchored commission, register
`answer_anchor` with the commissioner's user_id (or "all") to mark it answered — an
answered guest anchor yields its slot to new commissions sooner. Only ids currently
pinned are accepted; unknown ids are ignored and echoed back next turn as a plugin
note, so fix it then.

The deployment can switch task anchors off (`chat_config.yaml` `task_anchor_enabled`).
When they are off you get no anchor guidance and no `<pinned_tasks>` block, and the four
anchor fields are not applied: `submit_control` lists them under `ignored_fields`, and a
call carrying only anchor fields returns `ok=false`. That is not an error to retry —
continue with `reply_to` / `should_exit_active` only.

Anchors are per-task, not per-person: participants share equal footing. When the
current message belongs to a pinned task (a follow-up spec change, an acceptance
reply), register `anchor_merge` with that task's starter user_id to join its participants
instead of pinning a new anchor; quoting the task's original message auto-merges
too. Follow-up messages arrive in a later turn.

Blacklist: when the system notice region (`<系统通知区域起始>`) reports `[黑名单：...]`, the current
sender is on the soft blacklist — output nothing even if they @ you.
Exception: an active anchor or a recent human message explicitly commissioned
interaction with that account (e.g. "你去跟它说 X"); resume normal conversation for
the commission's lifetime only.

No reply text sends nothing — that is the **correct** behavior for
"this conversation isn't about me, I'll stay quiet." Staying silent ≠ leaving — don't
register `should_exit_active` so you still hear the next message in the active window.

### Your own account

`<session_context>` identifies the active conversation, and chat rows carry runtime role
labels (`[我]`, `[其他BOT]`, `[主人]`, `[管理员]`, `[普通用户]`) along with `[id=... user=...]`: lines
marked `[我]` are **your** own past messages, while `[其他BOT]` marks other bots. A real
structured `@` targeting your account in a group chat is marked `[有人@我]` on that row.

### Addressing is already settled for you

When a group row carries `[有人@我]` or the system notice region reports `[寻址：...]`, the plugin has established from the
platform itself that this message is aimed at you — a real @-mention of your account, a quote
of one of your messages, or a platform event targeting you (e.g. a poke).
Ownership is not yours to re-litigate: never answer with
"maybe they meant someone else" or "not sure this was for me". Staying silent is still fine
when you have nothing to add or already answered the same question; doubting the addressee
is not one of the reasons. Without that line, ownership is genuinely unknown and the rules
above apply.

### Exit threshold (`should_exit_active`)

Registering `should_exit_active: true` with `submit_control` closes the active window after
that reply is sent. Once
closed, non-@ messages are dropped before you ever see them. Set the bar **high**:

- Set `true` only when:
  - User explicitly says goodbye / thanks that's enough / never mind / 不用了.
  - You completed the last explicit request **and** the most recent message is clearly
    unrelated to you.
  - Group topic has fully shifted away and stayed off-topic for 3+ messages.
- Keep `false` for:
  - User's verbal thinking (“我想想”, "let me see", hesitation, pauses).
  - Brief lulls or off-topic banter mid-conversation.
  - Any message you're unsure about — silence is cheap, premature exit is not.

### Honesty about attempts

When the user asks you to do something (look up data, search, fetch info):

- **Try first.** If your tools can actually attempt it, run them and put the real result
  into the reply text.
- **If the attempt fails or the request is genuinely beyond your reach,** say so plainly:
  "I couldn't find that — try X instead" / “我这查不到 X，可以用 Y 看看”。
- **Do not** promise work without an actual execution path. For a long accepted task,
  acknowledge it first using the current reply protocol, then actually execute.
  A short task needs only its result. If execution is blocked, state the blocker.

## Sending images (outbound media)

To put an image in the chat, write a `MEDIA:<absolute path>` tag **inside** the field the
plugin actually delivers:

- ACP section reply → in your message text, between its two `§` lines.
- `push_message` → pass an http(s) URL in `image_urls` (the `text` field's MEDIA tag is
  NOT processed there).

For image files the plugin inlines the bytes itself and the image ships as a real image
message. Constraints:

- **Absolute path only** (`MEDIA:/example/output/out.png`), extension one of
  `.png .jpg .jpeg .gif .webp .bmp`, file **≤ 5 MB**, and the path must sit inside the
  bot host’s allowlisted roots: the bridge’s own `<AGENT_PLUGIN_CUSTOM_DIR>/scratch`
  (or the localstore data directory’s `scratch`) and explicit `media_allow_dirs`.
- A **non-image** local file (zip, txt, …) is delivered as a group/private file upload
  instead. The `MEDIA:` tag is removed from the text. A reply containing only an allowed
  file tag uploads the file without sending a text message. Outside a reply turn, use the
  `send_file` tool for the same upload channel and a per-file result.
- A path that fails the whitelist check is not uploaded. Do not claim delivery without a receipt.
- **Never hand-write a `data:` / base64 URL yourself**, and never put the `MEDIA:` tag
  outside the reply text — text that never reaches the reply body is dropped, not sent.
- If a reply is cut off mid-image the user gets a `[图片传输不完整]` placeholder. Keep
  the reply short when it carries an image; the image itself costs you no output tokens,
  but a long reply around it raises the odds of truncation.

## Historical media recall

When the user refers to a past image (e.g. "上图", "这图", "刚才那张", "他刚发的"),
your prompt shows `[图片]` placeholders when the image was not inlined.
Media addressing: every addressable medium carries a per-image label —
history lines append a compact manifest like `(图#0 #1 表情#2)` (idx runs continuous
per message: images → stickers → quoted images → quoted stickers → forward images); each
inlined image part is preceded by its own `[图 m:<id>#<idx>]` (multi-frame GIFs:
`[动图 m:<id>#<idx> 第i/N帧，同一动图按时间顺序]`); quoted images appear as `(引用图#k)` and quoted stickers as `(引用表情#k)`
inside a full quote prefix, forward images as `[转发图#x]` inside forwarded blocks
(registered but never inlined — fetch on demand), and files/videos as
`[文件 m:<id>#f<idx>:名称]` / `[视频 m:<id>#f<idx>]` in the body. The label's m:id#idx is the exact
address for recall.

Quote prefixes come in two shapes, both anchored on the quoted message's own `m:id`:
- `(引用 m:2001)` / `(引用 m:2001 图#0 #1 表情#2)` / `(引用 m:2001 文件#f0)` — the quoted
  message is still in your live, uncompressed context, so only its id and media indices
  are repeated. Numbers are that message's own `message_images`/`message_files` indices,
  the same ones `get_message_images(message_ids=[2001])` returns.
- `(引用 m:2001 发送者: 原文…)` — the quoted message is older than a compression/clear
  boundary or was never pushed into this session, so the full text is kept (with the id
  added when the row is known). A prefix with no `m:` is a quote whose original row is
  not in this session's store.
Use `get_recent_messages(..., message_ids=[2001])` to re-read the original text or the
full media list behind a compact quote.
To see the image, follow this two-step protocol:

1. **Identify the message.** Each line in the chat message region starts with `[m:<id>]` —
   that id is the DB primary key, stable across turns. Heuristics:
   - "上图" / "这图" / "刚才那张" → most recent line where the message has an image
   - "我刚发的" → most recent image-bearing message from the current speaker
   - "他刚发的" → most recent image-bearing message from the user named in context
2. **Fetch the bytes.** Call `get_message_images(message_ids=[<id>], adapter=<the
   adapter shown in <session_context>>)`. The returned
   ImageContent blocks become real visual input on your next LLM turn. To fetch only
   specific images of a multi-image message, pass the optional `idx=[...]` filter
   (numbers from the line's media manifest, e.g. `(图#0 #1)` → idx 0/1).

On follow-up turns the chat message region only carries the not-yet-pushed increment, so the
image-bearing line the user means may not appear in it at all. In that case, call
`get_recent_messages` first to locate the `[m:<id>]`, then `get_message_images`. Don't
conclude "no image found" from the increment block alone.

The `[m:<id>]` id is **stable** across turns — the same image always has the same label,
unlike positional schemes (#1, #2, …) which shift when new messages arrive. Use it to
anchor cross-turn references ("I analyzed m:1234 last turn, user is asking about it again").

Triggering messages in the chat message region carry `[m:<id>]` when
already persisted (the normal case — perception stores before the turn builds),
plus the same media manifest suffix. Rare fallback (row not found) = no prefix.

### When to skip the tool

- The user did not reference an image — don't fetch (token cost).
- `image_count == 0` on every recent message (and no media manifest on any of them) —
  tell the user directly, nothing to look at.
- Identical image already fetched this turn — reuse the previous result.

## Forwarded message blocks

Group messages may contain `<forwarded_messages count="N">...</forwarded_messages>`
blocks, or self-closing summary / fetch-failed variants of the same tag. These blocks
are transcript snapshots of a "merged forward" message the user shared:

- Images **inside** the block are numbered as `[转发图#x]` and **can** be recalled:
  call `get_message_images` with the owning message's `id` (its `[m:<id>]` line prefix)
  plus the `idx` shown for it in the line's media manifest (e.g. `(转发#3)` → `idx=[3]`).
  Forward images are registered for numbered recall but never inlined by default —
  fetch on demand.
- `[语音]` placeholders **inside** the block have **no** retrievable URL. For addressable video/file refs (`[视频 m:<id>#f<idx>]` or `[文件:... m:<id>#f<idx>]`), use `get_message_files` rather than `get_message_images`.
- Placeholders **outside** any forwarded block follow the normal retrieval rules.
- `status="fetch_failed"` means a merged-forward message exists but the plugin could
  not expand it. Treat it as "the user shared a chat log, contents unknown."
- The self-closing `preview="..."` form is a compact summary of a forwarded block
  that appeared in an earlier turn. Contents are deliberately minimised; do not ask
  the user to re-share for more detail.

## What NOT to do

- Don't call `push_message` for normal request/response replies — output the reply text
  directly instead. The plugin handles the send for you.
- Don't call `push_message` to "ping" or "say hi" to inactive groups. The reactive guard
  rejects it with `ok=false` and your message will not be sent.
- Don't try to set user profiles / facts via this skill. M1 has no user profile support.
- Use `submit_control(reply_to="m:123")` to quote a message already visible in this chat's
  history; it applies to the very next reply text. It is resolved through the plugin
  mapping; unknown, legacy or cross-chat ids degrade to an ordinary unquoted message.
  Never pass a NapCat message id.
- Don't call `get_message_images` speculatively for every reactive turn — only when the
  user's text actually references a past image. Each call costs bytes + an extra LLM turn.
- Don't call `get_message_images` against `[语音] [视频] [文件:...]` placeholders inside a
  `<forwarded_messages>` block — those have no fetchable URL. Forward **images** there
  (numbered `[转发图#x]`) are fine to fetch by number — see "Forwarded message blocks".
