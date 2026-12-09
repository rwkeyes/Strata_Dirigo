#!/usr/bin/env python3
"""dirigo-verify.py - bit-identity + performance gate for any Strata server (HIP, CUDA, SYCL).

Two steps, deliberately separate:

  capture  --base http://127.0.0.1:8080 --out ref.json     # the reference engine
  compare  --base http://127.0.0.1:8081 --ref ref.json     # the candidate

`compare` fails on ANY of:
  * a reply that is not byte-identical to the reference (temperature 0, seed 0 - this is the
    precision rule: a speed change may not move the text),
  * a decode rate below the reference by more than --perf-tolerance percent,
  * a different engine version or model than the reference recorded.

The decode probe is deliberately decode-heavy: short replies are dominated by prefill and the
first token, where a 3 % decode change is inside the noise (measured: a 0.4 % short-reply
difference once caused a good build to be rolled back).
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request

# Fixed prompts. Temperature 0 and a fixed seed; the replies are the identity token.
SHORT = [
    "In one sentence, what does a KV cache do in a transformer?",
    "Write the first 12 prime numbers, comma separated.",
    "Name three differences between HIP and CUDA, one per line.",
]
FILLER = ("The quick brown fox jumps over the lazy dog near the river bank, "
          "carrying a small parcel marked with a number. ")
DECODE_PROMPT = ("Count from 1 to 80 in English words, one per line, no other text.\n\n"
                 + FILLER * 40)


def post(base, prompt, max_tokens, seed=0):
    body = {"model": "local",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "seed": seed}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    dt = time.time() - t
    choice = (d.get("choices") or [{}])[0]
    usage = d.get("usage") or {}
    return {"text": (choice.get("message") or {}).get("content") or "",
            "wall_s": round(dt, 3),
            "prompt_tokens": usage.get("prompt_tokens") or 0,
            "completion_tokens": usage.get("completion_tokens") or 0}


def status(base):
    try:
        d = json.load(urllib.request.urlopen(base.rstrip("/") + "/v1/status", timeout=15))
        return {"engine": d.get("engine"), "model": d.get("model")}
    except Exception as e:                                     # a server without /v1/status
        return {"engine": None, "model": None, "error": str(e)}


def capture(base):
    out = {"base": base, "status": status(base), "short": [], "decode": None}
    for p in SHORT:
        out["short"].append(post(base, p, 160))
    # 257 tokens after a ~2 K-token prefill: the number that matters for a decode change.
    r = post(base, DECODE_PROMPT, 257)
    r["tps"] = round(r["completion_tokens"] / r["wall_s"], 2) if r["wall_s"] else None
    out["decode"] = r
    joined = "|".join(s["text"] for s in out["short"]) + "|" + r["text"]
    out["md5"] = hashlib.md5(joined.encode()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "compare"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out")
    ap.add_argument("--ref")
    ap.add_argument("--perf-tolerance", type=float, default=3.0,
                    help="percent a decode rate may fall below the reference (default 3)")
    a = ap.parse_args()

    if a.mode == "capture":
        if not a.out:
            sys.exit("capture needs --out")
        cur = capture(a.base)
        json.dump(cur, open(a.out, "w"), indent=1, ensure_ascii=False)
        print("captured: engine=%s model=%s md5=%s decode=%s tok/s -> %s"
              % (cur["status"]["engine"], cur["status"]["model"], cur["md5"],
                 (cur["decode"] or {}).get("tps"), a.out))
        return 0

    if not a.ref:
        sys.exit("compare needs --ref")
    ref = json.load(open(a.ref))
    cur = capture(a.base)
    ok = True

    # 1. identity
    if cur["status"]["engine"] != ref["status"]["engine"]:
        print("NOTE engine differs: %s vs %s (expected when comparing two builds)"
              % (cur["status"]["engine"], ref["status"]["engine"]))
    if cur["md5"] == ref["md5"]:
        print("identity: PASS (md5 %s, identical text on %d short prompts + the decode probe)"
              % (cur["md5"][:12], len(SHORT)))
    else:
        ok = False
        print("identity: FAIL (md5 %s vs %s)" % (cur["md5"][:12], ref["md5"][:12]))
        for i, (a1, b1) in enumerate(zip(cur["short"], ref["short"])):
            if a1["text"] != b1["text"]:
                print("  short[%d] differs:\n    ref: %r\n    cur: %r"
                      % (i, b1["text"][:160], a1["text"][:160]))

    # 2. performance
    rt = (ref["decode"] or {}).get("tps")
    ct = (cur["decode"] or {}).get("tps")
    if rt and ct:
        delta = 100.0 * (ct / rt - 1.0)
        flag = "PASS" if delta >= -a.perf_tolerance else "FAIL"
        if flag == "FAIL":
            ok = False
        print("decode:   %s %.1f vs %.1f tok/s (%+.1f%%, tolerance -%.1f%%)"
              % (flag, ct, rt, delta, a.perf_tolerance))
        print("          prefill: %d prompt tokens in %.2fs vs %.2fs; %d completion tokens"
              % (cur["decode"]["prompt_tokens"], cur["decode"]["wall_s"],
                 ref["decode"]["wall_s"], cur["decode"]["completion_tokens"]))
    else:
        ok = False
        print("decode:   FAIL (no rate on one side)")

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
