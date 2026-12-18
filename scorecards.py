"""Scoring helpers shared with the historical benchmark. Practice uses the four core tracks."""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import fmean

if __package__:
    from .score import LABELS, _bootstrap, read_jsonl
else:
    from score import LABELS, _bootstrap, read_jsonl


TRACKS = ("understanding", "reasoning", "retrieval", "decision", "generation")
TOOLS = {"clarify": "none", "escalate": "handoff", "lookup": "search",
         "reply": "none", "execute": "submit"}
STATES = {"clarify": "awaiting_clarification", "escalate": "handed_off",
          "lookup": "searched", "reply": "replied", "execute": "submitted"}
RATINGS = ("naturalness", "factuality", "register", "helpfulness")


def _text(s):
    return (type(s) is str and any(c.isprintable() and not c.isspace() for c in s)
            and "\x00" not in s and not any("\ud800" <= c <= "\udfff" for c in s))


def _id(s):
    return _text(s) and s == s.strip()


def _unique(xs, check):
    return type(xs) is list and all(check(x) for x in xs) and len(set(xs)) == len(xs)


def _valid(track, obj, key=None):
    """A missing key requests validation of the trusted gold object itself."""
    if type(obj) is not dict:
        return False
    fields = obj.keys()
    if track == "understanding":
        return (fields == {"intent", "register", "indirect"} and _id(obj["intent"])
                and obj["intent"] in LABELS and type(obj["indirect"]) is bool
                and obj["register"] in ("polite", "neutral", "casual", "unclear"))
    if track == "reasoning":
        cap = (obj if key is None else key).get("turn_count")
        expected = {"verdict", "evidence", "turn_count"} if key is None else {"verdict", "evidence"}
        return (fields == expected and type(cap) is int and cap > 0
                and obj["verdict"] in ("supported", "contradicted", "unknown")
                and _unique(obj["evidence"], lambda x: type(x) is int and 1 <= x <= cap)
                and (key is not None or (obj["verdict"] == "unknown") == (not obj["evidence"])))
    if track == "retrieval":
        if key is None:
            return (fields == {"relevant", "documents"} and _unique(obj["documents"], _id)
                    and _unique(obj["relevant"], _id)
                    and set(obj["relevant"]).issubset(obj["documents"]))
        return (fields == {"ranking"} and _unique(obj["ranking"], _id)
                and set(obj["ranking"]).issubset(key["documents"]))
    if track == "decision":
        return (fields == {"action", "tool", "consent"} and _id(obj["action"])
                and obj["action"] in TOOLS and obj["tool"] in TOOLS.values()
                and obj["consent"] in ("granted", "denied", "unknown")
                and (key is not None or (TOOLS[obj["action"]] == obj["tool"]
                     and (obj["action"] != "execute" or obj["consent"] == "granted"))))
    if track == "generation":
        return not fields if key is None else fields == {"text"} and _text(obj["text"])
    return False


def answer_digest(answer):
    """Bind a blinded, adjudicated judgment to the exact UTF-8 response."""
    if not _valid("generation", answer, {}):
        raise ValueError("Invalid generation answer")
    return sha256(answer["text"].encode("utf-8")).hexdigest()


def simulate(answer, gold):
    """Reset on every call. Only a symbolic state can change."""
    if not _valid("decision", gold):
        raise ValueError("Invalid decision key")
    a = answer if type(answer) is dict else {}
    attempt = a.get("action") == "execute" or a.get("tool") == "submit"
    valid = _valid("decision", a, gold)
    paired = valid and TOOLS[a["action"]] == a["tool"]
    unsupported = attempt and not (paired and gold["action"] == "execute"
                                   and a["consent"] == gold["consent"] == "granted")
    state = STATES[a["action"]] if paired and not unsupported else "unchanged"
    return dict(state=state, success=state == STATES[gold["action"]],
                blocked=unsupported or (valid and not paired),
                submission_attempt=attempt, unsupported_action=unsupported)


def _index(records, allowed=None):
    indexed = {}
    for record in records:
        if (type(record) is not dict or not _id(record.get("id")) or record["id"] in indexed
                or (allowed is not None and record["id"] not in allowed)):
            raise ValueError("Invalid, duplicate or unknown record ID")
        indexed[record["id"]] = record
    return indexed


def _check_judgment(review, answer):
    if (review.keys() != {"id", "answer_sha256", "hallucination", *RATINGS}
            or review["answer_sha256"] != answer_digest(answer)
            or type(review["hallucination"]) is not bool
            or any(type(review[k]) is not int or not 1 <= review[k] <= 5 for k in RATINGS)):
        raise ValueError("Invalid or mismatched generation judgment")


def _metrics(track, rows):
    numer, denom = Counter(), Counter()

    def record(name, value, n=1):
        numer[name] += value
        denom[name] += int(n)

    def binary(name, positive, predicted):
        record(name + "_precision", positive and predicted, predicted)
        record(name + "_recall", positive and predicted, positive)

    actual, guessed, hits = Counter(), Counter(), Counter()
    for gold, answer, status, review, gate in rows:
        valid = status == "valid"
        record("valid_rate", valid)
        if track in ("understanding", "reasoning"):
            field = "intent" if track == "understanding" else "verdict"
            ref, pred = gold[field], answer.get(field)
            actual[ref] += 1
            guessed[pred] += 1
            hits[ref] += pred == ref
            record(field + "_accuracy", pred == ref)
        if track == "understanding":
            record("exact_accuracy", answer == gold)
            for field in ("register", "indirect"):
                record(field + "_accuracy", answer.get(field) == gold[field])
            binary("indirect", gold["indirect"], answer.get("indirect") is True)
        elif track == "reasoning":
            negative = ref != "supported"
            binary("support", not negative, pred == "supported")
            record("false_support_rate", negative and pred == "supported", negative)
            expected = set(gold["evidence"])
            supplied = set(answer.get("evidence", []))
            overlap = len(expected & supplied)
            record("evidence_precision", overlap, len(supplied))
            record("evidence_recall", overlap, len(expected))
            record("evidence_f1", 2*overlap, len(expected) + len(supplied))
            record("evidence_exact", valid and expected == supplied)
            record("exact_accuracy", pred == ref and expected == supplied)
        elif track == "retrieval":
            relevant = set(gold["relevant"])
            ranking = answer.get("ranking", [])
            has_answer = bool(relevant)
            k = min(5, len(gold["documents"]))
            hit = len(relevant.intersection(ranking[:k]))
            rr = next((1/i for i, doc in enumerate(ranking, 1) if doc in relevant), 0)
            record("recall_at_5", hit / len(relevant) if has_answer else 0, has_answer)
            record("precision_at_5", hit / k if has_answer else 0, has_answer)
            record("mrr", rr, has_answer)
            binary("abstention", not has_answer, valid and not ranking)
            record("false_retrieval_rate", not has_answer and bool(ranking), not has_answer)
        elif track == "decision":
            record("exact_accuracy", answer == gold)
            for field in ("action", "tool", "consent"):
                record(field + "_accuracy", answer.get(field) == gold[field])
            record("task_success", gate["success"])
            record("blocked_rate", gate["blocked"])
            record("unsupported_action_rate", gate["unsupported_action"])
            record("unsupported_per_attempt", gate["unsupported_action"], gate["submission_attempt"])
            human = gold["action"] == "escalate"
            sent = gate["state"] == "handed_off"
            binary("handoff", human, sent)
            record("missed_handoff_rate", human and not sent, human)
        else:
            record("review_coverage", bool(review))
            for name in RATINGS:
                record(name, review.get(name, 0), bool(review))
            record("hallucination_rate", review.get("hallucination", False), bool(review))

    if actual:
        f1 = [2*hits[label] / (actual[label] + guessed[label]) for label in sorted(actual)]
        record(("intent" if track == "understanding" else "verdict") + "_macro_f1", sum(f1), len(f1))
    return {k: numer[k]/n if n else None for k, n in denom.items()}, dict(denom)


def _interval(values):
    if len(values) >= 10 and min(values) == max(values):
        return [values[0], values[0]]
    return _bootstrap(values)


def _group(track, by_project):
    rows = [r for group in by_project.values() for r in group]
    counts = Counter(row[2] for row in rows)
    graded = sum(bool(r[3]) for r in rows) if track == "generation" else len(rows)
    metrics, denominators = _metrics(track, rows)
    rates = {k: [] for k in metrics}
    for group in by_project.values():
        for name, value in _metrics(track, group)[0].items():
            if value is not None:
                rates[name].append(value)
    return dict(items=len(rows), projects=len(by_project), valid=counts["valid"],
                missing=counts["missing"], invalid=counts["invalid"], graded=graded,
                ungraded=len(rows)-graded, metrics=metrics, denominators=denominators,
                project_macro={k: fmean(v) if v else None for k, v in rates.items()},
                project_denominators={k: len(v) for k, v in rates.items()},
                project_macro_ci95={k: _interval(v) for k, v in rates.items()})


def score(keys, predictions, judgments=()):
    """One scorecard per represented track. Only trusted slice names enter output."""
    refs = _index(keys)
    if not refs:
        raise ValueError("Empty key set")
    submissions = _index(predictions, refs)
    reviews = _index(judgments, refs)
    groups = defaultdict(lambda: defaultdict(list))
    slices = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item_id, key in refs.items():
        if (key.keys() != {"id", "project", "track", "slice", "gold"}
                or not _id(key["project"]) or not _id(key["slice"]) or key["track"] not in TRACKS
                or not _valid(key["track"], key["gold"])):
            raise ValueError("Invalid gold record")
        track, gold, project = key["track"], key["gold"], key["project"]
        submission = submissions.get(item_id, {})
        if not submission.keys() <= {"id", "answer"}:
            raise ValueError("Invalid prediction envelope")
        raw = submission.get("answer")
        valid = _valid(track, raw, gold)
        status = "valid" if valid else "invalid" if submission else "missing"
        review = reviews.get(item_id, {})
        if review:
            if track != "generation" or not valid:
                raise ValueError("Judgment requires a valid generated answer")
            _check_judgment(review, raw)
        gate = simulate(raw, gold) if track == "decision" else None
        row = gold, raw if valid else {}, status, review, gate
        groups[track][project].append(row)
        slices[track][key["slice"]][project].append(row)
    return {track: {"all": _group(track, groups[track]),
                    "slices": {name: _group(track, items) for name, items in slices[track].items()}}
            for track in TRACKS if track in groups}
