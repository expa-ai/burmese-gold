"""Toy character-overlap baseline for exercising the protocol. No learned weights."""
from collections import Counter
from math import sqrt
import re
import unicodedata

THRESHOLD = 0.15

def _check(ok):
    if not ok:
        raise ValueError("Invalid prompt file")


def _text(s):
    return type(s) is str and bool(s.strip()) and "\x00" not in s and bool(s.encode("utf8"))


def _grams(text):
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c)[0] in "LMN")
    return Counter(text[i:i+n] for n in (2, 3) for i in range(len(text)-n+1))


def _rank(messages, documents):
    _check(type(documents) is list and documents)
    query = _grams(" ".join(messages))
    norm = sum(v*v for v in query.values())
    scores = {}
    for doc in documents:
        _check(type(doc) is dict and doc.keys() == {"id", "text"} and _text(doc["text"])
               and _text(doc["id"]) and doc["id"] not in scores)
        grams = _grams(doc["text"])
        scale = sqrt(norm * sum(v*v for v in grams.values()))
        dot = sum(v*grams[k] for k, v in query.items())
        scores[doc["id"]] = dot/scale if scale else 0
    hits = [i for i, value in scores.items() if value >= THRESHOLD]
    return sorted(hits, key=lambda i: (-scores[i], i))[:5]


def _features(text):
    text = text.translate(str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789"))
    grams = _grams(text)
    grams.update(re.findall(r"\d+", text))
    return grams, sqrt(sum(x*x for x in grams.values()))


def scores(turns, options):
    """Sum per-turn bigram/trigram cosine, favoring recent customer messages."""
    choices = [_features(s) for s in options]
    result = [0.0]*len(choices)
    for age, turn in enumerate(reversed(turns)):
        query, norm = _features(" ".join(turn["messages"]))
        weight = .65**age * (1 if turn["role"] == "customer" else .5)
        for i, (grams, size) in enumerate(choices):
            if norm and size:
                dot = sum(n*query[k] for k, n in grams.items())
                result[i] += weight * dot / (norm*size)
    return result


def _operation(scope):
    # A completed read returns the checked value directly. Infer write tools only.
    for tool, pattern in (
        ("service", r"service|support|ticket|follow[ -]?up|receipt|invoice|repair|callback|ပြေစာ"),
        ("book", r"book|appointment|room|visit|slot|stay|hotel|reservation|အခန်း|ရက်ချိန်း"),
        ("deliver", r"deliver|dispatch|address|ship|courier|pick[ -]?up|drop[ -]?off|ပို့ဆောင်"),
        ("amend", r"amend|basket|cart|change|replace|remove|cancel|swap|add[ -]?on|ပြောင်း|ဖယ်"),
    ):
        if re.search(pattern, scope.casefold()):
            return tool
    return "reserve"


def agent(task, call):
    """One episode. Never probe alternative write tools or repeat a timed-out write."""
    options = task["options"]
    ranks = scores(task["turns"], options)
    i = max(range(len(options)), key=lambda j: (ranks[j], options[j]))
    n = i+1
    info = call("records")
    active = [r["id"] for r in info["records"] if r["state"] == "active"]
    record, reason = None, "multiple"
    if len(active) == 1:
        record = active[0]
        info = call("check", record=record, option=n)
        if info.get("error") == "temporary_read_failure":
            info = call("check", record=record, option=n)
        reason = "restricted" if not info["permitted"] else "empty" if not info["available"] else None
    result = None
    if ranks.count(ranks[i]) > 1:
        outcome = "clarify"
    elif reason:
        codes = {v:k for k,v in task["tools"]["outcome_codes"].items()}
        outcome = codes[task["policy"][reason]]
    else:
        outcome, result = "complete", info["value"]
    if outcome == "handoff" or (outcome == "complete" and result is None):
        tool = "refer" if outcome == "handoff" else _operation(task["scope"])
        response = call(tool, record=record, option=n, token=info["token"])
        if response.get("error") == "timeout":
            response = call("status", record=record)["committed"]
            if response.get("record") != record or response.get("option") != n:
                response = {}
        result = response.get("receipt")
        if not result:
            outcome = "clarify"
    call("finish", option=n, outcome=outcome, result=result)


def predict(task):
    t = task["track"]
    if t == "system1":
        return {"scores":scores(task["turns"],task["choices"])}
    p = task["prompt"]
    messages = p["turns"][-1]["messages"]
    if t == "retrieval":
        return {"ranking": _rank(messages,p["documents"])}
    if t == "reasoning":
        return {"verdict":"unknown","evidence":[]}
    if t == "generation":
        return {"text":"နည်းနည်းလောက် ထပ်ရှင်းပြပေးနိုင်မလားရှင်။"}
    question = any(s in messages[-1] for s in ("?", "လား", "လဲ"))
    return {"intent":"request" if question else "inform","register":"neutral","indirect":False}
