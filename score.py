"""Shared scorer helpers for the fictional practice set."""
import random
import json
from statistics import fmean, quantiles
LABELS = ('accept', 'ack', 'correct', 'decline', 'inform', 'request', 'unclear')

def _object(fields):
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("Duplicate JSON field")
    return obj


def _reject_constant(_):
    raise ValueError("Invalid JSON number")


def read_jsonl(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line, object_pairs_hook=_object, parse_constant=_reject_constant)
                for line in lines]


def _bootstrap(values):
    """Resample whole projects. Each value already counts both members of every pair."""
    if len(values) < 10:
        return None
    rng = random.Random(20261217)
    rates = sorted(values)
    draws = [fmean(rng.choices(rates, k=len(rates))) for _ in range(5000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]
