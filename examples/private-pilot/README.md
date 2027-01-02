# Private pilot: the scoring server on a Tailscale network

Runs the QuantumWallop server on a machine you control and makes it reachable only from your own
[Tailscale](https://tailscale.com) network (tailnet). Transaction files stay on that machine, no port is opened on
it, and analysts get a normal `https://` address. Research demo, not financial advice.

```
analyst's laptop --(encrypted, tailnet only)--> tailscale container --(localhost)--> quantumwallop container
```

Using it for a company, a pilot included, needs written permission from Atmaca: see the [license](../../LICENSE).

## Start it

You need Docker with Compose 2.24 or newer, and a Tailscale account.

1. Turn on MagicDNS and HTTPS certificates on the admin console's [DNS page](https://login.tailscale.com/admin/dns)
   ([guide](https://tailscale.com/docs/how-to/set-up-https-certificates)). Certificate names are public, so keep
   customer names out of `TS_HOSTNAME`.
2. Create a one-off [auth key](https://login.tailscale.com/admin/settings/keys).
3. In this folder:

   ```bash
   cp .env.example .env      # paste the key as TS_AUTHKEY
   docker compose up -d
   docker compose ps         # both containers should become "healthy"
   ```

4. On a device in the same tailnet, open `https://quantumwallop.<your-tailnet>.ts.net`. The API is at the same
   address: `/api/health`, `/api/score`, `/api/rank`, and `/mcp` for AI assistants on a device in the tailnet.

After the first start, delete the key from `.env`: the device's identity is kept in a Docker volume. Device logins
expire after 180 days by default; tag the device or turn off its key expiry for a longer pilot.

## Who can open it

Everyone your tailnet's access rules allow. A new tailnet allows all of its members, so to limit the pilot to some
people, tag the device (`tag:fraud-pilot`) and add a grant in the policy file:

```json
"grants": [{ "src": ["group:fraud-team"], "dst": ["tag:fraud-pilot"], "ip": ["tcp:443"] }]
```

This only limits access if no broader rule, such as the default allow-all one, still applies. To let in one person
from outside, [share the device](https://tailscale.com/docs/features/sharing) instead; you can revoke it at any
time.

`serve/serve.json` keeps Tailscale Funnel off, so the server is not on the public internet.

## What leaves the machine

- At startup the server downloads its models from Hugging Face, and the Leaderboard tab reads public results from
  GitHub. To use your own checkpoint instead, see "Run it on your own servers" in the [main README](../../README.md).
- Tailscale's service sees device names and connection metadata. The traffic is encrypted end to end.

## If it doesn't work

| Problem | Likely cause |
|---|---|
| `tailscale` container keeps restarting | The auth key is used up or expired. Put a new one in `.env`. |
| `http://quantumwallop:7860` works, the `https://` address doesn't | HTTPS is off for the tailnet (step 1). Turn it on, then `docker compose restart`. |
| `401` from the API | `API_KEY` is set; send it as the `X-API-Key` header. |

Stop with `docker compose down`. Add `-v` to also delete the device's identity, then remove it in the admin console.
