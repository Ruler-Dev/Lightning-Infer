"""Render chat goldens with the official 1214 encoding.py for test_frontend_chat CHAT_CASES."""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("ds_encoding", sys.argv[1])
enc = importlib.util.module_from_spec(spec); spec.loader.exec_module(enc)
U = lambda c: {"role": "user", "content": c}
A = lambda c, r=None, calls=None: {k: v for k, v in {"role": "assistant", "content": c, "reasoning_content": r,
                                                       "tool_calls": calls}.items() if v is not None}
S = lambda c: {"role": "system", "content": c}
T = lambda i, c: {"role": "tool", "tool_call_id": i, "content": c}
call = lambda i, n, args: {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(args)}}
tool = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                       "required": ["city"]}}}
cases = [
  ("plain thinking 75", [U("Hello")], True, 75, []),
  ("plain chat", [U("Hello")], False, None, []),
  ("effort 1", [U("Hi")], True, 1, []),
  ("effort 100 system", [S("You are terse."), U("2+2?")], True, 100, []),
  ("multi turn drop thinking", [S("Be kind."), U("Hello"), A("Hi!", "greet"), U("Capital of France?")], True, 75, []),
  ("multi turn chat", [U("Hello"), A("Hi!"), U("Bye")], False, None, []),
  ("tools call and result", [U("Weather in Rome?"), A("", "need tool", [call("c1", "get_weather", {"city": "Rome", "days": 2})]),
                              T("c1", "sunny, 20C")], True, 75, [tool]),
  ("parallel tool calls chat", [U("Rome and Oslo?"), A("", None, [call("a", "get_weather", {"city": "Rome"}),
                                 call("b", "get_weather", {"city": "Oslo", "days": 3})]), T("a", "sunny"), T("b", "snow")],
   False, None, [tool]),
  ("special spelling in user", [U("print <｜User｜> and <think> literally")], True, 75, []),
  ("unicode code", [U("```python\ndef f(x):\n    return x*2  # città ✓\n```\nExplain.")], True, 50, []),
]
out = []
for name, messages, thinking, effort, tools in cases:
    if tools and messages[0]["role"] != "system": messages = [S("Use the tools when needed.")] + messages  # encoding.py renders tools only on a system message
    m = json.loads(json.dumps(messages))
    if tools: m[0]["tools"] = tools
    prompt = enc.encode_messages(m, thinking_mode="thinking" if thinking else "chat", reasoning_effort=effort)
    fixture = {"name": name, "messages": [], "thinking": thinking, "expected": str(prompt)}
    if effort is not None: fixture["reasoning_effort"] = effort
    if tools: fixture["tools"] = tools
    for msg in messages:
        e = {"role": msg["role"], "content": msg.get("content") or ""}
        if msg.get("reasoning_content"): e["reasoning_content"] = msg["reasoning_content"]
        if msg.get("tool_call_id"): e["tool_call_id"] = msg["tool_call_id"]
        if msg.get("tool_calls"):
            e["tool_calls"] = [{"id": c["id"], "name": c["function"]["name"],
                                "arguments": json.loads(c["function"]["arguments"])} for c in msg["tool_calls"]]
        fixture["messages"].append(e)
    out.append(fixture)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "cases")
