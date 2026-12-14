"""Send one synthetic 16K request to a local standalone llama-server."""
import json
import os
from urllib.request import ProxyHandler, Request, build_opener

opener = build_opener(ProxyHandler({}))


def request(port, path, payload):
    url = f"http://127.0.0.1:{port}/{path}"
    req = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with opener.open(req, timeout=600) as response:
        return json.load(response)


def long_case(port, size, n_predict):
    intro = (
        "Read these telemetry summaries, then explain the most plausible causes of recurring errors. "
        "Organize the explanation into observations, hypotheses, and validation steps.\n\n"
    )
    records = []
    for i in range(size // 18 + 1):
        records.append(
            f"Record {i + 1:04d}: station {(17*i)%97:02d}, sample {(31*i)%997:03d}; "
            f"temperature {9 + (7*i)%44} C, interval {5 + (11*i)%60} ms, "
            f"bias estimate {(29*i)%197 - 98} ppm, rejected observations {(13*i)%21}.\n"
        )
    tail = "\nSummarize the patterns and propose three validation steps.\nAnswer:"
    prefix = request(port, "tokenize", {"content": intro, "add_special": True})["tokens"]
    middle = request(port, "tokenize", {"content": "".join(records)})["tokens"]
    suffix = request(port, "tokenize", {"content": tail})["tokens"]
    tokens = prefix + middle[:size - len(prefix) - len(suffix)] + suffix
    if len(tokens) != size:
        raise RuntimeError(f"expected {size} prompt tokens, got {len(tokens)}")
    return "completion", {
        "prompt": tokens, "n_predict": n_predict or 192, "temperature": 0, "seed": 42,
        "ignore_eos": True, "cache_prompt": False,
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "18081"))
    endpoint, body = long_case(port, 16384, 192)
    timings = request(port, endpoint, body)["timings"]
    if (timings["prompt_n"], timings["predicted_n"], timings["cache_n"], timings.get("draft_n", 0)) != (16384, 192, 0, 0):
        raise RuntimeError(timings)
    print(json.dumps(timings, indent=2))
    print("PP %.3f, TG %.3f token/s" % (16384000 / timings["prompt_ms"], 191000 / timings["predicted_ms"]))
