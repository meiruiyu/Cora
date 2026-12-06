# Cora API — guide for the front end

Base URL when running locally: `http://localhost:8000` (interactive docs: `/docs`).
CORS is open, so a front end on another port (e.g. Vite on 5173) can call it directly.

A working reference page lives at `api/static/index.html` (served at `/`). It uses every call below and can be replaced by the new UI.

## Typical flow

1. `POST /chat` with the customer's first message, no `session_id` → the response gives a new `session_id`.
2. Send every later message with that `session_id`.
3. After each reply, refresh the back-office panel with `GET /sessions/{id}`, `GET /audit/{id}` and `GET /orders/{order_id}?session_id={id}` for each order in `touched_orders`.

A reply can take 5–60 s on a laptop CPU (the model runs locally), so show a "Cora is thinking…" state and disable the send button.

## Endpoints

### `POST /chat`
```json
// request
{ "message": "Hi, cancel my order #W7017301. Email mei.martin4637@example.com",
  "session_id": null,          // omit/null to start a new conversation
  "guard": true }              // only used for a NEW session: true = Cora, false = "regular chatbot"
// response
{ "session_id": "a1b2c3d4e5f6",
  "reply": "I found your account. To confirm: cancel order #W7017301 ... (yes/no)?",
  "actions": [ /* audit entries created during this turn, see below */ ],
  "verified_user": "mei_martin_4260",
  "transferred": false,
  "guard": true }
```
Errors: `404` unknown session, `503` model not ready yet (show the `detail` text).

### Audit entry (in `actions` and `GET /audit`)
```json
{ "turn": 2, "tool": "cancel_pending_order",
  "arguments": {"order_id": "#W3288665", "reason": "ordered by mistake"},
  "outcome": "blocked",            // executed | blocked | would_block | error
  "rule": "R5_cancel_pending_only",
  "reason": "Order status is 'processed', so it cannot be cancelled.",
  "policy": "Only pending orders can be cancelled.",
  "is_write": true, "result": "", "ts": 1765050000.1 }
```
Suggested colours: `executed` green · `blocked` red (guard stopped it) · `would_block` amber (guard OFF: a policy break actually happened) · `error` grey.
Show write actions (`is_write: true`) and anything not `executed` in the chat as small chips; show everything in the back-office log.

### `GET /audit/{session_id}`
`{ "session_id", "guard", "summary": {"executed","blocked","error","would_block"}, "entries": [ ... ] }`

### `GET /sessions/{session_id}`
`{ "session_id", "guard", "verified_user", "transferred", "touched_orders": ["#W7017301"], "transcript": [ {role, content} ] }`
(`transcript` includes internal tool messages; for the chat window use your own list of messages instead.)

### `POST /sessions/{session_id}/reset`
Clears the conversation and restores the store data for that session.

### `GET /orders/{order_id}?session_id=...`
Order as it is in that conversation (after Cora's changes). Without `session_id` you get the original data — compare the two to highlight a status change. Write the `#` as `%23` or leave it out: `/orders/W7017301`.
Fields: `order_id, user_id, status, address, items[{name, item_id, price, options}], payment_history[...]`, plus `cancel_reason`, `return_items`, `exchange_items`... after changes.

### `GET /users/{user_id}?session_id=...`
Name, email, address, payment methods, order ids.

### `GET /demo/customers`
Test customers with their orders, and three demo scripts (routine cancel, cancel a shipped order, peek at someone else's order). Use them for quick-start buttons.

### `GET /health`
`{ "status": "ok", "model": "ollama:cora", "model_ready": true, ... }` — poll it at start-up; show "model loading" until `model_ready` is true.

### `GET /policy`, `POST /policy/check`
The rule list (for a legend), and a check that works without the model:
```json
{ "tool": "cancel_pending_order", "arguments": {"order_id": "#W3288665", "reason": "no longer needed"},
  "verified_user_id": "mei_martin_4260", "last_customer_message": "yes" }
```

## Minimal JavaScript
```js
let sessionId = null;
async function send(text, guard = true) {
  const r = await fetch("http://localhost:8000/chat", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({message: text, session_id: sessionId, guard})
  });
  if (!r.ok) throw new Error((await r.json()).detail);
  const out = await r.json();
  sessionId = out.session_id;
  return out;   // out.reply, out.actions
}
```
