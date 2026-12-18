"""Score four-way choices in the order presented. All reported accuracies use the full key set
unless an attempt, confidence threshold or other subset is explicitly indicated.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean, quantiles
from sys import float_info

if __package__:
    from .scorecards import _id, _index
else:
    from scorecards import _id, _index


def _choice(value):
    return type(value) is int and 1 <= value <= 4


def _number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _check_key(key):
    if (key.keys() != {"id", "project", "skill", "pick", "critical"}
            or not _id(key["project"]) or not _id(key["skill"])
            or not _choice(key["pick"]) or type(key["critical"]) is not list
            or not all(_choice(x) and x != key["pick"] for x in key["critical"])
            or len(set(key["critical"])) != len(key["critical"])):
        raise ValueError("Invalid System 1 key")


@dataclass(frozen=True)
class _Row:
    key: dict
    status: str
    choice: int | None = None
    confidence: float | None = None
    latency: float | None = None
    tie: bool = False

    @property
    def correct(self):
        return self.choice == self.key["pick"]


def _row(key, pred):
    if pred is None:
        return _Row(key, "missing")
    answer = pred.get("answer")
    latency = pred.get("latency_ms")
    if (type(answer) is not dict or not pred.keys() <= {"id", "answer", "latency_ms"}
            or ("latency_ms" in pred and not (_number(latency) and 0 <= latency <= float_info.max))):
        return _Row(key, "invalid")
    if answer.keys() == {"scores"}:
        scores = answer["scores"]
        if type(scores) is not list or len(scores) != 4 or not all(map(_number, scores)):
            return _Row(key, "invalid")
        best = max(scores)
        if scores.count(best) > 1:
            return _Row(key, "deferred", latency=latency, tie=True)
        return _Row(key, "attempted", scores.index(best) + 1, latency=latency)
    if answer == {"choice": None}:
        return _Row(key, "deferred", latency=latency)
    confidence = answer.get("confidence")
    if (not answer.keys() <= {"choice", "confidence"} or not _choice(answer.get("choice"))
            or ("confidence" in answer and not (_number(confidence) and 0 <= confidence <= 1))):
        return _Row(key, "invalid")
    return _Row(key, "attempted", answer["choice"], confidence, latency)


def _interval(projects):
    """Resample clusters with replacement, preserving each project's item count."""
    if len(projects) < 10:
        return None
    clusters = sorted(projects.values())
    rng = Random(20261217)
    draws = []
    for _ in range(5000):
        sample = rng.choices(clusters, k=len(clusters))
        correct, total = zip(*sample)
        draws.append(sum(correct) / sum(total))
    cuts = quantiles(draws, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _summary(rows):
    counts = Counter(r.status for r in rows)
    n, attempts = len(rows), counts["attempted"]
    correct = sum(r.correct for r in rows)
    critical = sum(r.choice in r.key["critical"] for r in rows)
    projects = defaultdict(lambda: [0, 0])
    for row in rows:
        cluster = projects[row.key["project"]]
        cluster[0] += row.correct
        cluster[1] += 1
    return dict(items=n, projects=len(projects), correct=correct, accuracy=correct/n,
                accuracy_ci95=_interval(projects), attempted=attempts, coverage=attempts/n,
                attempted_accuracy=correct/attempts if attempts else None,
                deferred=counts["deferred"], score_ties=sum(r.tie for r in rows),
                invalid=counts["invalid"], missing=counts["missing"],
                critical_errors=critical, critical_rate=critical/n,
                critical_per_attempt=critical/attempts if attempts else None)


def _calibration(rows):
    """Binary calibration of the chosen answer being correct, on stated probabilities only."""
    rated = [r for r in rows if r.confidence is not None]
    groups = defaultdict(list)
    for r in rated:
        groups[min(9, int(r.confidence * 10))].append(r)
    bins = [dict(lower=i/10, upper=(i+1)/10, items=len(group),
                 confidence=fmean(r.confidence for r in group),
                 accuracy=fmean(r.correct for r in group))
            for i, group in sorted(groups.items())]
    brier = fmean((r.confidence-r.correct)**2 for r in rated) if rated else None
    ece = sum(b["items"]*abs(b["confidence"]-b["accuracy"]) for b in bins)/len(rated) if rated else None
    ranked = sorted(rated, key=lambda r: r.confidence, reverse=True)
    selective = []
    for target in (25, 50, 75, 90, 100):
        count = (len(rows)*target + 99)//100
        if count > len(ranked):
            break
        threshold = ranked[count-1].confidence
        # Treat tied confidences identically, even when this exceeds target coverage.
        selected = [r for r in ranked if r.confidence >= threshold]
        selective.append(dict(target_coverage=target/100, coverage=len(selected)/len(rows),
                              items=len(selected), accuracy=fmean(r.correct for r in selected),
                              min_confidence=threshold))
    return dict(items=len(rated), brier=brier, ece=ece, bins=bins), selective


def _latency(rows):
    samples = sorted(float(r.latency) for r in rows if r.latency is not None)

    def percentile(p):
        if not samples:
            return None
        index = (len(samples)-1)*p
        low = int(index)
        if low == len(samples)-1:
            return samples[low]
        return samples[low] + (samples[low+1]-samples[low])*(index-low)

    # Serial rate only. Scaling avoids overflow for large but finite timings.
    rate = None
    if len(samples) == len(rows) and samples[-1] > 0:
        mean = samples[-1] * fmean(x/samples[-1] for x in samples)
        if mean and isfinite(1000/mean):
            rate = 1000/mean
    return dict(timed=len(samples), p50_ms=percentile(.5), p95_ms=percentile(.95),
                items_per_second=rate)


def _position(rows):
    """Counts in displayed order. Separate attempts so deferrals do not look like slot bias."""
    gold, attempted_gold, choices, correct = ([0]*4 for _ in range(4))
    for row in rows:
        slot = row.key["pick"]-1
        gold[slot] += 1
        if row.choice is not None:
            attempted_gold[slot] += 1
            choices[row.choice-1] += 1
            correct[slot] += row.correct
    n = sum(choices)
    return dict(gold=gold, attempted_gold=attempted_gold, choices=choices,
                accuracy_by_gold=[k/m if m else None for k, m in zip(correct, gold)],
                max_share_gap=max(abs(x-y) for x, y in zip(choices, attempted_gold))/n if n else None)


def score(keys, predictions):
    """Return aggregate fractions. Reject bad keys and unmatchable or duplicate IDs."""
    refs = _index(keys)
    if not refs:
        raise ValueError("Empty System 1 key set")
    predictions = _index(predictions, refs)
    rows, skills = [], defaultdict(list)
    for item_id, key in refs.items():
        _check_key(key)
        row = _row(key, predictions.get(item_id))
        rows.append(row)
        skills[key["skill"]].append(row)
    calibration, selective = _calibration(rows)
    return dict(_summary(rows), by_skill={s: _summary(group) for s, group in sorted(skills.items())},
                calibration=calibration, selective=selective,
                latency=_latency(rows), position=_position(rows))
