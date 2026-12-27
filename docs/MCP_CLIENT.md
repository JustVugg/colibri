# Remote MCP servers in the chat UI

Colibri's chat UI can connect to external [Model Context Protocol](https://modelcontextprotocol.io)
servers over the Streamable HTTP transport. Add a server by its URL in the **MCP servers** page
(the plug button in the left rail), and its tools become available to the model in chat.

This is the client side. Colibri's own stdio MCP server, which lets an AI coding assistant
install and run colibri, is a separate feature: see [MCP_SERVER.md](MCP_SERVER.md).

## Add and use a server

1. Open **MCP servers** in the left rail.
2. Enter a name and the server's remote URL (`https://...` or `http://...` on a public address).
   If the server needs authentication, put the bearer token in the token field. The token is
   stored on the machine that runs the UI and is never sent to the browser.
3. Press **Add server**. The UI initializes an MCP session, lists the server's tools and shows
   their descriptions and input schemas.
4. Turn individual tools on or off. Enabled tools are offered to the model in every chat turn.
5. Use **Disconnect**, **Connect** or **Remove** on the server card. A lost session reconnects
   once when a tool call gets HTTP 404.

The status badge shows **Disconnected**, **Connecting**, **Connected** or **Error**, and the card
shows connection and tool execution errors.

## Protocol

- Transport: Streamable HTTP (`POST` JSON-RPC 2.0, `Accept: application/json, text/event-stream`).
  JSON and SSE responses are both accepted; the `Mcp-Session-Id` header is kept and sent back.
- Initialization negotiates protocol versions `2025-06-18`, `2025-03-26` and `2024-11-05`,
  sends `notifications/initialized`, then discovers tools with `tools/list` (paginated).
- Tool calls use `tools/call`. Text, embedded resource text and `structuredContent` are returned
  to the model. Images and audio are noted but not passed through. Tool results are capped at
  64 KiB and marked as untrusted data.
- Server notifications and server-initiated requests are ignored: the UI never executes code or
  instructions from a server.

## Security

- **SSRF**: only `http` and `https` URLs without credentials are accepted. The host is resolved
  and every address must be public. Loopback, private, link-local, broadcast, multicast,
  reserved, unspecified, cloud metadata addresses (`169.254.169.254`, `100.100.100.200`,
  `metadata.google.internal`) and IPv4-mapped IPv6 addresses are refused. The socket connects
  to the address that passed the check, so a second DNS answer cannot reach a private service.
  Redirects are re-checked; only safe `307`/`308` redirects to public URLs are followed, up to 3.
- **Credentials**: tokens stay in the UI server's config file
  (`~/.local/share/colibri/remote-mcp.json` on Linux, `%LOCALAPPDATA%\colibri\remote-mcp.json`
  on Windows, `~/Library/Application Support/colibri/remote-mcp.json` on macOS; override with
  `COLIBRI_MCP_CONFIG`). The file is written with mode `0600` where the OS supports it. The
  browser only sees `has_auth`, never the token. Tokens are removed from error text.
- **Untrusted servers**: descriptions, schemas and results are data. Descriptions are prefixed
  and truncated before they reach the model; results are wrapped with an untrusted-data note.
  Tool arguments are validated against the server's input schema before `tools/call`.
- **Limits**: 15 s request timeout (adjustable in `ui/mcp.py`), 256 KiB request body, 4 MiB
  response body, 500 tools, 64 KiB schema and tool result.
- **Routes**: `/mcp/*` routes use the same page-only guard as the other local routes: loopback
  caller, loopback `Host`, and for `POST` the `X-Colibri-UI` header and JSON content type.

## API (used by the page)

| Method and path | Use |
|---|---|
| `GET /mcp/servers` | list servers: status, error, tools, `has_auth` |
| `POST /mcp/servers` | add `{name, url, token}` and connect |
| `POST /mcp/servers/<id>/connect` | connect or reconnect |
| `POST /mcp/servers/<id>/disconnect` | close the session |
| `POST /mcp/servers/<id>/tool` | `{name, enabled}` for one tool |
| `DELETE /mcp/servers/<id>` | remove the server |
| `GET /mcp/chat-tools` | enabled tools as OpenAI function definitions |
| `POST /mcp/call` | `{name, arguments}`: run one enabled tool |

## Tests

`c/tests/test_ui_mcp.py` uses mocked Streamable HTTP MCP servers for initialization, discovery,
JSON and SSE replies, pagination, execution, multiple servers, tool toggles, disconnects and
reconnects, expired sessions, invalid URLs, SSRF and redirect refusal, authentication failures,
malformed responses, timeouts, size limits, schema validation, token redaction and the UI routes.

```bash
cd c && python3 -m unittest discover -s tests -p 'test_ui_mcp.py' -v
```

No model or GGUF file is needed. The tests reach loopback mock servers only.
