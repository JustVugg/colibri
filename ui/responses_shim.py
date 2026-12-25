"""The Responses API (POST /v1/responses, the only one Codex speaks since it dropped
wire_api = "chat") over colibri's chat completions: the request translated into a chat request,
the chat stream translated back into Responses events. Standard library only.

Text, reasoning and function calls. Codex's freeform tools (type "custom", apply_patch's grammar)
go to the model as a function of one string argument, "input", and come back as
custom_tool_call items; hosted tools (web search, image generation) are left out. Reasoning
items Codex sends back are not part of a chat history and are dropped."""
import http.client, json, time, uuid
import select, socket, threading
from contextlib import contextmanager

MAX_BODY = 32 << 20


class UnsupportedParameterError(ValueError):
    def __init__(self, message, param=None):
        super().__init__(message)
        self.param = param


def _text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
                out.append(p.get("text") or "")
            elif isinstance(p, str):
                out.append(p)
        return "".join(out)
    return "" if content is None else json.dumps(content)


def _user_content(content):
    if isinstance(content, str):
        return content
    parts, img = [], False
    for p in content or []:
        if not isinstance(p, dict):
            continue
        t = p.get("type")
        if t in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": p.get("text") or ""})
        elif t == "input_image":
            u = p.get("image_url")
            u = u if isinstance(u, str) else (u or {}).get("url")
            if u:
                parts.append({"type": "image_url", "image_url": {"url": u}})
                img = True
        elif t == "input_file":
            raise UnsupportedParameterError("`input_file` content parts are not supported.", param="input")
    return parts if img else "".join(x["text"] for x in parts)


def to_chat(body):
    """(chat request, names of the freeform tools)"""
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    if body.get("previous_response_id") is not None:
        raise UnsupportedParameterError(
            "`previous_response_id` is not supported: colibri is stateless; pass the full `input` history instead.",
            param="previous_response_id",
        )
    if body.get("conversation") is not None:
        raise UnsupportedParameterError(
            "`conversation` is not supported: colibri is stateless; pass the full `input` history instead.",
            param="conversation",
        )
    msgs, tools, custom = [], [], set()
    if body.get("instructions"):
        msgs.append({"role": "system", "content": body["instructions"]})
    for t in body.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        if t.get("type") == "function":
            tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                                           "parameters": t.get("parameters") or {"type": "object", "properties": {}}}})
        elif t.get("type") == "custom":
            custom.add(t["name"])
            desc, fmt = t.get("description") or "", t.get("format") or {}
            if fmt.get("type") == "grammar" and fmt.get("definition"):
                desc += "\n\nThe input follows this grammar (%s):\n%s" % (fmt.get("syntax") or "lark", fmt["definition"])
            tools.append({"type": "function", "function": {"name": t["name"], "description": desc, "parameters": {
                "type": "object", "properties": {"input": {"type": "string", "description": "the tool's whole input, as the grammar says"}},
                "required": ["input"]}}})
    inp = body.get("input")
    if isinstance(inp, str):
        inp = [{"type": "message", "role": "user", "content": inp}]
    asst = None   # the assistant message that consecutive calls join
    for it in inp or []:
        if not isinstance(it, dict):
            continue
        ty = it.get("type") or ("message" if "role" in it else "")
        if ty == "message":
            role = {"developer": "system"}.get(it.get("role"), it.get("role") or "user")
            if role == "assistant":
                asst = {"role": "assistant", "content": _text_of(it.get("content"))}
                msgs.append(asst)
            else:
                asst = None
                msgs.append({"role": role, "content": _user_content(it.get("content")) if role == "user" else _text_of(it.get("content"))})
        elif ty in ("function_call", "custom_tool_call"):
            args = it.get("arguments") if ty == "function_call" else json.dumps({"input": it.get("input") or ""})
            if asst is None:
                asst = {"role": "assistant", "content": None}
                msgs.append(asst)
            asst.setdefault("tool_calls", []).append({"id": it.get("call_id") or it.get("id") or "call_" + uuid.uuid4().hex[:12],
                                                      "type": "function", "function": {"name": it.get("name") or "", "arguments": args or "{}"}})
        elif ty in ("function_call_output", "custom_tool_call_output"):
            asst = None
            out = it.get("output")
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id") or "", "content": out if isinstance(out, str) else _text_of(out)})
        elif ty == "item_reference":
            raise UnsupportedParameterError(
                "`item_reference` input items are not supported; pass the full item content instead.",
                param="input",
            )
        elif ty == "input_file":
            raise UnsupportedParameterError(
                "`input_file` input items are not supported.",
                param="input",
            )
    # the chat templates take one system message, first: the instructions and the developer
    # messages ahead of the conversation joined into it, a later one as the user's
    head, rest, started = [], [], False
    for m in msgs:
        if m["role"] == "system" and not started:
            head.append(m["content"] if isinstance(m["content"], str) else _text_of(m["content"]))
        elif m["role"] == "system":
            rest.append({"role": "user", "content": m["content"]})
        else:
            started = True
            rest.append(m)
    msgs = ([{"role": "system", "content": "\n\n".join(x for x in head if x)}] if head else []) + rest
    chat = {"model": body.get("model"), "messages": msgs, "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        chat["tools"] = tools
    if body.get("tool_choice") in ("auto", "none", "required"):
        chat["tool_choice"] = body["tool_choice"]
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") in ("function", "custom") and choice.get("name"):
        chat["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
    if body.get("parallel_tool_calls") is not None:
        chat["parallel_tool_calls"] = bool(body["parallel_tool_calls"])
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
        chat["reasoning_effort"] = reasoning["effort"]
    text = body.get("text")
    fmt = text.get("format") if isinstance(text, dict) else None
    if fmt is not None:
        chat["response_format"] = ({"type": "json_schema", "json_schema": {
            k: v for k, v in fmt.items() if k != "type"}}
            if isinstance(fmt, dict) and fmt.get("type") == "json_schema" else fmt)
    for a, b in (("max_output_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p")):
        if body.get(a) is not None:
            chat[b] = body[a]
    return chat, custom


class Events:
    """chat stream chunks in, Responses events (SSE text) out"""

    def __init__(self, model, custom):
        self.rid, self.model, self.custom = "resp_" + uuid.uuid4().hex, model, custom
        self.seq, self.items, self.n = 0, [], 0
        self.msg = self.rsn = None
        self.calls, self.usage = {}, None
        self.incomplete_reason = None
        self.error = None

    def ev(self, typ, **kw):
        kw = {"type": typ, "sequence_number": self.seq, **kw}
        self.seq += 1
        return "event: %s\ndata: %s\n\n" % (typ, json.dumps(kw))

    def response(self, status):
        if status == "completed" and self.error:
            status = "failed"
        if status == "completed" and self.incomplete_reason:
            status = "incomplete"
        r = {"id": self.rid, "object": "response", "created_at": int(time.time()), "status": status, "model": self.model,
             "output": list(self.items)}
        if status == "failed":
            r["error"] = self.error
        if status == "incomplete":
            r["incomplete_details"] = {"reason": self.incomplete_reason}
        if status in ("completed", "incomplete"):
            u = self.usage or {}
            pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
            details = u.get("prompt_tokens_details")
            cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
            r["usage"] = {"input_tokens": pt, "input_tokens_details": {"cached_tokens": cached}, "output_tokens": ct,
                          "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": pt + ct}
        return r

    def start(self):
        return self.ev("response.created", response=self.response("in_progress")) + \
            self.ev("response.in_progress", response=self.response("in_progress"))

    def _close_rsn(self):
        if not self.rsn:
            return ""
        r, self.rsn = self.rsn, None
        item = {"type": "reasoning", "id": r["id"], "summary": [{"type": "summary_text", "text": r["text"]}]}
        self.items.append(item)
        return self.ev("response.reasoning_summary_text.done", item_id=r["id"], output_index=r["i"], summary_index=0, text=r["text"]) + \
            self.ev("response.reasoning_summary_part.done", item_id=r["id"], output_index=r["i"], summary_index=0,
                    part={"type": "summary_text", "text": r["text"]}) + \
            self.ev("response.output_item.done", output_index=r["i"], item=item)

    def _close_msg(self):
        if not self.msg:
            return ""
        m, self.msg = self.msg, None
        part = {"type": "output_text", "text": m["text"], "annotations": []}
        item = {"type": "message", "id": m["id"], "role": "assistant", "status": "incomplete" if self.incomplete_reason or self.error else "completed", "content": [part]}
        self.items.append(item)
        return self.ev("response.output_text.done", item_id=m["id"], output_index=m["i"], content_index=0, text=m["text"]) + \
            self.ev("response.content_part.done", item_id=m["id"], output_index=m["i"], content_index=0, part=part) + \
            self.ev("response.output_item.done", output_index=m["i"], item=item)

    def chunk(self, d):
        out = []
        if isinstance(d.get("usage"), dict):
            self.usage = d["usage"]
        for ch in d.get("choices") or []:
            reason = ch.get("finish_reason")
            if reason in ("length", "content_filter"):
                self.incomplete_reason = "max_output_tokens" if reason == "length" else reason
            delta = ch.get("delta") or {}
            r = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(r, str) and r:
                if not self.rsn:
                    out.append(self._close_msg())
                    self.rsn = {"id": "rs_" + uuid.uuid4().hex, "i": self.n, "text": ""}
                    self.n += 1
                    out.append(self.ev("response.output_item.added", output_index=self.rsn["i"],
                                       item={"type": "reasoning", "id": self.rsn["id"], "summary": []}))
                    out.append(self.ev("response.reasoning_summary_part.added", item_id=self.rsn["id"], output_index=self.rsn["i"],
                                       summary_index=0, part={"type": "summary_text", "text": ""}))
                self.rsn["text"] += r
                out.append(self.ev("response.reasoning_summary_text.delta", item_id=self.rsn["id"], output_index=self.rsn["i"],
                                   summary_index=0, delta=r))
            c = delta.get("content")
            if isinstance(c, str) and c:
                out.append(self._close_rsn())
                if not self.msg:
                    self.msg = {"id": "msg_" + uuid.uuid4().hex, "i": self.n, "text": ""}
                    self.n += 1
                    out.append(self.ev("response.output_item.added", output_index=self.msg["i"],
                                       item={"type": "message", "id": self.msg["id"], "role": "assistant", "status": "in_progress", "content": []}))
                    out.append(self.ev("response.content_part.added", item_id=self.msg["id"], output_index=self.msg["i"], content_index=0,
                                       part={"type": "output_text", "text": "", "annotations": []}))
                self.msg["text"] += c
                out.append(self.ev("response.output_text.delta", item_id=self.msg["id"], output_index=self.msg["i"], content_index=0, delta=c))
            for tc in delta.get("tool_calls") or []:
                e = self.calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                if tc.get("id"):
                    e["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    e["name"] = fn["name"] if not e["name"] else e["name"]
                e["args"] += fn.get("arguments") or ""
        return "".join(out)

    def finish(self):
        out = [self._close_rsn(), self._close_msg()]
        for idx in sorted(self.calls):
            e = self.calls[idx]
            cid, iid, i = e["id"] or "call_" + uuid.uuid4().hex[:12], "fc_" + uuid.uuid4().hex, self.n
            self.n += 1
            if e["name"] in self.custom:
                try:
                    raw = json.loads(e["args"] or "{}").get("input", "")
                except (ValueError, AttributeError):
                    raw = e["args"]
                item = {"type": "custom_tool_call", "id": iid, "call_id": cid, "name": e["name"], "input": raw if isinstance(raw, str) else json.dumps(raw)}
                out.append(self.ev("response.output_item.added", output_index=i, item=dict(item, input="")))
                out.append(self.ev("response.custom_tool_call_input.delta", item_id=iid, output_index=i, delta=item["input"]))
                out.append(self.ev("response.custom_tool_call_input.done", item_id=iid, output_index=i, input=item["input"]))
            else:
                item = {"type": "function_call", "id": iid, "call_id": cid, "name": e["name"], "arguments": e["args"] or "{}", "status": "incomplete" if self.incomplete_reason or self.error else "completed"}
                out.append(self.ev("response.output_item.added", output_index=i, item=dict(item, arguments="", status="in_progress")))
                out.append(self.ev("response.function_call_arguments.delta", item_id=iid, output_index=i, delta=item["arguments"]))
                out.append(self.ev("response.function_call_arguments.done", item_id=iid, output_index=i, arguments=item["arguments"]))
            self.items.append(item)
            out.append(self.ev("response.output_item.done", output_index=i, item=item))
        response = self.response("completed")
        out.append(self.ev("response." + response["status"], response=response))
        return "".join(out)


def _chat_events(response):
    """Complete SSE data events, including multiline fields and split reads."""
    buf, data = b"", []
    while True:
        chunk = response.read1(65536)
        if not chunk:
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if not line:
                if data:
                    yield b"\n".join(data)
                    data = []
                continue
            field, _, value = line.partition(b":")
            if field == b"data":
                data.append(value[1:] if value.startswith(b" ") else value)


@contextmanager
def _cancel_on_disconnect(h, conn):
    # Capture the connected socket: getresponse may clear conn.sock for a
    # Connection: close response while its file still owns this same descriptor.
    upstream = conn.sock
    stopped, disconnected = threading.Event(), threading.Event()

    def watch():
        while not stopped.wait(0.05):
            try:
                readable, _, _ = select.select([h.connection], [], [], 0)
                if not readable:
                    continue
                # On systems that retain unread data after a reset, peeking
                # only the queue head never reaches the pending socket error.
                # SO_ERROR retrieves and clears it, so treat any error as a
                # failed frontend connection before inspecting queued data.
                if h.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                    raise ConnectionResetError("frontend socket error")
                if h.connection.recv(1, socket.MSG_PEEK) == b"":
                    # FIN closes only the peer's write side. It may still be
                    # reading its response; do not cancel that valid request.
                    return
                continue
            except ConnectionResetError:
                disconnected.set()
            except (OSError, ValueError):
                return
            try:
                upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

    watcher = threading.Thread(target=watch, name="responses-disconnect", daemon=True)
    watcher.start()
    try:
        yield disconnected
    except (OSError, http.client.HTTPException):
        if not disconnected.is_set():
            raise
    finally:
        stopped.set()
        conn.close()
        watcher.join()


def gateway_connection(backend, timeout=3600):
    """A connection to the gateway at `backend` (a parsed URL): TLS for an https:// one (a TLS
    front for the gateway), with the scheme's own port when the URL names none."""
    if backend.scheme == "https":
        return http.client.HTTPSConnection(backend.hostname, backend.port or 443, timeout=timeout)
    return http.client.HTTPConnection(backend.hostname, backend.port or 80, timeout=timeout)


def body_length(h):
    """The request body's length on handler h, by the gateway's rule (read_json): one Content-Length
    of digits and no Transfer-Encoding (#3381). There is no decoder for either here, and a body read
    by a guessed length leaves bytes that the kept-alive connection parses as the next request, so
    anything else gets 400 and the connection closed; None then, the answer already sent."""
    lengths = h.headers.get_all("Content-Length") or []
    if h.headers.get_all("Transfer-Encoding"):
        msg = "Transfer-Encoding is not supported; send one Content-Length."
    elif len(lengths) > 1:
        msg = "Multiple Content-Length headers are not supported."
    elif lengths and not (lengths[0].strip().isascii() and lengths[0].strip().isdigit()):
        msg = "Invalid Content-Length header."   # int() would take a sign, "_" or other scripts' digits
    else:
        return int(lengths[0]) if lengths else 0
    h.close_connection = True
    _err(h, 400, msg)
    return None


def serve(h, backend, auth=None):
    """POST /v1/responses on handler h, against the colibri gateway at `backend` (a parsed URL)"""
    n = body_length(h)
    if n is None:
        return
    if n <= 0 or n > MAX_BODY:
        return _err(h, 413 if n > MAX_BODY else 400, "request body missing or too large")
    try:
        body = json.loads(h.rfile.read(n))
        chat, custom = to_chat(body)
    except UnsupportedParameterError as e:
        return _err(h, 400, str(e), err_code="unsupported_parameter", param=e.param)
    except (ValueError, TypeError, AttributeError) as e:
        return _err(h, 400, "not a Responses request: %s" % e)
    headers = {"Content-Type": "application/json"}
    if h.headers.get("Authorization"):
        headers["Authorization"] = h.headers["Authorization"]
    elif auth:
        headers["Authorization"] = auth
    conn = gateway_connection(backend)
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(chat), headers=headers)
    except OSError as e:
        conn.close()
        return _err(h, 502, "colibri non risponde su %s: %s" % (backend.netloc, e))
    with _cancel_on_disconnect(h, conn) as disconnected:
        try:
            resp = conn.getresponse()
        except OSError as e:
            if disconnected.is_set():
                return
            return _err(h, 502, "colibri non risponde su %s: %s" % (backend.netloc, e))
        try:
            if resp.status != 200:
                raw = resp.read(65536)
                if not disconnected.is_set():
                    return _err(h, resp.status, _upstream_error(raw))
                return
            ev = Events(body.get("model") or chat.get("model") or "colibri", custom)
            streaming = body.get("stream", False)

            def send(s):
                if streaming and s:
                    b = s.encode()
                    h.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
                    h.wfile.flush()
            try:
                if streaming:
                    h.send_response(200)
                    h.send_header("Content-Type", "text/event-stream")
                    h.send_header("Cache-Control", "no-store")
                    h.send_header("Transfer-Encoding", "chunked")
                    h.end_headers()
                send(ev.start())
                done = finished = False
                try:
                    for data in _chat_events(resp):
                        if data.strip() == b"[DONE]":
                            done = True
                            break
                        chunk = json.loads(data)
                        if not isinstance(chunk, dict):
                            raise ValueError("invalid upstream chat chunk")
                        if "error" in chunk:
                            error = chunk["error"]
                            message = error.get("message") if isinstance(error, dict) else None
                            raise ValueError("upstream error: " + (message if isinstance(message, str) else "request failed"))
                        choices = chunk.get("choices") or []
                        if not isinstance(choices, list):
                            raise ValueError("invalid upstream choices")
                        for choice in choices:
                            if not isinstance(choice, dict):
                                raise ValueError("invalid upstream choice")
                            reason = choice.get("finish_reason")
                            if reason is not None:
                                if reason not in ("stop", "length", "tool_calls", "function_call", "content_filter"):
                                    raise ValueError("invalid upstream finish reason")
                                finished = True
                        usage = chunk.get("usage")
                        if usage is not None:
                            if not isinstance(usage, dict):
                                raise ValueError("invalid upstream usage")
                            for field in ("prompt_tokens", "completion_tokens"):
                                count = usage.get(field)
                                if count is not None and (type(count) is not int or count < 0):
                                    raise ValueError("invalid upstream " + field)
                            details = usage.get("prompt_tokens_details")
                            if details is not None:
                                if not isinstance(details, dict):
                                    raise ValueError("invalid upstream prompt_tokens_details")
                                cached = details.get("cached_tokens")
                                if cached is not None and (type(cached) is not int or cached < 0):
                                    raise ValueError("invalid upstream cached_tokens")
                        send(ev.chunk(chunk))
                    if not done or not finished:
                        raise ValueError("upstream stream ended before completion")
                except (ValueError, TypeError, AttributeError, OSError, http.client.HTTPException) as error:
                    if disconnected.is_set():
                        return   # the client reset: nobody to report the cut upstream to
                    ev.error = {"code": "server_error", "message": str(error)}
                send(ev.finish())
                if streaming:
                    h.wfile.write(b"0\r\n\r\n")
                    h.wfile.flush()
                else:
                    out = json.dumps(ev.response("completed")).encode()
                    h.send_response(200)
                    h.send_header("Content-Type", "application/json")
                    h.send_header("Content-Length", str(len(out)))
                    h.end_headers()
                    h.wfile.write(out)
            except (BrokenPipeError, ConnectionResetError):
                pass   # Codex went away: closing upstream stops the engine
        finally:
            resp.close()


_ERROR_TYPES = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error"}


def _upstream_error(raw):
    """the gateway's error object as it sent it ({"error": {...}}: message, type, param, code), or
    its body as the message when that is not such an object (#3481)"""
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    if isinstance(obj, dict) and isinstance(obj.get("error"), dict) and isinstance(obj["error"].get("message"), str):
        return obj["error"]
    return raw.decode("utf-8", "replace")[:2000]


def _err(h, code, msg, err_code=None, param=None):
    """msg: a message, or an upstream error object passed on as it is"""
    err = dict(msg) if isinstance(msg, dict) else {"message": msg}
    err.setdefault("type", _ERROR_TYPES.get(code, "invalid_request_error" if code < 500 else "server_error"))
    if err_code is not None:
        err["code"] = err_code
    if param is not None:
        err["param"] = param
    b = json.dumps({"error": err}).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(b)))
    h.end_headers()
    h.wfile.write(b)
