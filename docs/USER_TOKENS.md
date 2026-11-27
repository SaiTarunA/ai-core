# User tokens: how a service calls ai-core

**For:** any team whose service calls ai-core. In v1 that is only the Streams Node backend,
so the examples use Node. A future caller follows the same steps with its own caller name.
**What you build:** for every request your service sends to ai-core, a short-lived token
signed with a private key that only your service holds. This replaces any shared secret or
service token.

ai-core is reachable only from its trusted callers (v1: the Node backend), never from the apps
or the internet. Every call must carry a valid token, or ai-core answers `401`.

## 0. Your caller name

Each calling service has a **caller name** (the token's `iss`), agreed with the ai-core team:
lowercase letters, digits and `-`. Node's is **`streams-node`**. ai-core ties each of your keys
to your caller name, so your keys can only sign tokens for your service, and ai-core's logs,
limits and audit records show which service made each call.

## 1. How it works (Node as the example)

1. A Streams app calls Node as it does today. Node checks the user's session (`xauthtoken` +
   `agentid` against `authkeys`) and resolves the user, exactly as it does now. **No change.**
2. Node creates a small token saying who the user is (site, archive id, agent id), valid for
   60 seconds, and signs it with its **private key**.
3. Node calls ai-core with `Authorization: Bearer <token>`.
4. ai-core checks the signature with Node's **public key** and runs the request as that user.

The private key can create tokens; the public key can only check them. Only Node has the
private key, so only Node can create a token ai-core accepts. ai-core never sees the user's
`xauthtoken`.

## 2. One-time setup: the key pair

Generate an EC P-256 key pair (algorithm ES256). Do this once per environment (dev, beta, staging,
production), each with its own pair:

```bash
openssl genpkey -algorithm EC -pkeyopt ec_paramgen_curve:P-256 -out ai-core-signing-key.pem
openssl pkey -in ai-core-signing-key.pem -pubout -out ai-core-signing-key.pub.pem
```

Choose a **key id** for the pair, for example `node-prod-2026-11`. It goes into every token's
header so ai-core knows which public key to use.

| File | Where it goes | Secret? |
|---|---|---|
| `ai-core-signing-key.pem` (private) | Node servers only: a file readable only by Node's OS user (`chmod 600`), or your secret manager | **Yes.** Never in git, logs, chat, tickets or env files shared with other services |
| `ai-core-signing-key.pub.pem` (public) | Send it, with the key id and your caller name, to the ai-core team | No, but it must reach us through a trusted channel |

Anyone who has the private key can act as any user in ai-core. Treat it like a database root
password. If it leaks, tell the ai-core team immediately: we remove its public key and you
switch to a new pair (section 6).

## 3. The token

Header:

| Field | Value |
|---|---|
| `alg` | `ES256` |
| `kid` | Your key id, e.g. `node-prod-2026-11` |
| `typ` | `JWT` |

Claims (all required; **every value is a string**, including numeric ids):

| Claim | Value | Example |
|---|---|---|
| `iss` | Your caller name; must match the one your key is registered with | `"streams-node"` |
| `aud` | `ai-core` (one string, not a list) | `"ai-core"` |
| `sub` | The user's `im_archiveid` | `"900123"` |
| `site_id` | The user's `siteid` | `"42"` |
| `agent_id` | The user's `agentid` (username) | `"alice"` |
| `site_name` | The site's unique name (`sitename`), at most 50 characters; used for billing records | `"Acme Corp"` |
| `iat` | Issue time, Unix seconds | `1764150000` |
| `exp` | `iat` + at most 60 | `1764150060` |
| `jti` | A new random id for every token (UUID) | `"3f6c…"` |

Ids may contain only letters, digits and `. _ @ -`, at most 128 characters. Tell the ai-core
team if real usernames can contain anything else.

Do not put anything else in the token (no names, emails, `xauthtoken`, permissions). Its
content is readable by anyone who sees it; only the signature is protected.

## 4. Code (Node.js, `jose` package)

```bash
npm install jose
```

```js
// aiCoreAuth.js
import { readFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { SignJWT, importPKCS8 } from 'jose';

const KEY_ID = process.env.AI_CORE_SIGNING_KEY_ID;           // e.g. "node-prod-2026-11"
const KEY_PATH = process.env.AI_CORE_SIGNING_KEY_PATH;       // path to ai-core-signing-key.pem

// Load once at startup; fail fast if the key is missing or wrong.
const privateKey = await importPKCS8(readFileSync(KEY_PATH, 'utf8'), 'ES256');

/**
 * A fresh token for ONE request to ai-core.
 * `user` must be the user Node resolved from the verified session, never values from the
 * request's query string, body or headers.
 */
export async function aiCoreToken(user) {
  return new SignJWT({
    site_id: String(user.siteid),
    agent_id: String(user.agentid),
    site_name: String(user.sitename),
  })
    .setProtectedHeader({ alg: 'ES256', kid: KEY_ID, typ: 'JWT' })
    .setIssuer('streams-node')
    .setAudience('ai-core')
    .setSubject(String(user.im_archiveid))
    .setIssuedAt()
    .setExpirationTime('60s')
    .setJti(randomUUID())
    .sign(privateKey);
}
```

Calling ai-core:

```js
const response = await fetch(`${AI_CORE_URL}/v1/auth/me`, {
  headers: { Authorization: `Bearer ${await aiCoreToken(user)}` },
  signal: AbortSignal.timeout(30_000),
});
```

(If your code is CommonJS, `jose` v5 supports `require('jose')`; load the key in an async
startup step instead of top-level `await`.)

## 5. Rules

Must:
- **Sign a new token for every request**, including retries. Do not cache or reuse tokens:
  ai-core will reject a reused `jti`.
- Take `site_id`, `sub`, `agent_id` and `site_name` **only from the user resolved for the verified
  session.** Never from query parameters, the request body, headers, or anything the client
  sends. (Some existing handlers read `siteid` from the query string; none of those values may
  reach this token.)
- Resolve the user **fail-closed**: if the session lookup does not return exactly one active
  user row, do not call ai-core.
- Send the token **only** in the `Authorization` header, never in a URL.
- Keep server clocks in sync (NTP). ai-core allows 5 seconds of clock difference.

Must not:
- Forward the user's `xauthtoken` (or any other credential) to ai-core.
- Log the token, the private key, or full `Authorization` headers.
- Let the Streams apps (browser or mobile) obtain a token or call ai-core directly.
- Use a shared secret (HS256) or any algorithm other than ES256.

## 6. Key rotation (planned, or after a leak)

1. Generate a new pair with a new key id (section 2); send the public key and key id to the
   ai-core team.
2. ai-core adds the new public key **next to** the old one and confirms.
3. Your service switches to the new private key and key id.
4. Once no tokens with the old key id arrive (after a minute), ai-core removes the old key.

No downtime; tokens signed with either key work during the switch. After a leak, do it at
once and ai-core removes the leaked key immediately.

## 7. Responses

If the token is missing or invalid, ai-core answers:

```http
HTTP/1.1 401 Unauthorized
WWW-Authenticate: Bearer

{"error": {"code": "unauthenticated", "message": "Invalid or expired token.", "retryable": false, "hint": "..."}}
```

The reason is deliberately not given (it is in ai-core's logs; ask the ai-core team with the
time of the request). A `401` with a freshly signed token means a setup problem (wrong key,
key id, claims or clock), not a user problem: alert on it, do not retry in a loop.

All ai-core errors use the same shape: `{"error": {"code", "message", "retryable", "hint"}}`.

## 8. Testing it

- **Against a local ai-core:** give the ai-core team (or put in your local `.env.api`) your dev
  public key:

  ```
  AI_CORE_USER_TOKEN_KEYS={"<your key id>": {"issuer": "<your caller name>", "public_key": "<public key PEM with \n for newlines>"}}
  ```

  then call `GET /v1/auth/me` with a token. It returns the identity ai-core sees:
  `{"site_id", "archive_id", "agent_id", "site_name", "client"}`, where `client` is your caller
  name. Check it matches the logged-in user. The endpoint is permanent and reads no data.
- **Checklist before going live:**
  - [ ] Separate key pair per environment; private keys only on your servers, `chmod 600`.
  - [ ] Public keys, key ids and your caller name handed to the ai-core team.
  - [ ] A new token per request (two requests never share a `jti`).
  - [ ] Ids come from the verified session only; lookup fails closed.
  - [ ] Token only in the `Authorization` header; never logged.
  - [ ] `/v1/auth/me` returns the right user for users on two different sites.
  - [ ] A token from the dev key is rejected by beta/staging/production.
  - [ ] NTP running on your servers.
