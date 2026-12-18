"""Adapter template for practice.py. Replace only the tracks you want to test."""
import demo


def predict(task):
    # Understanding, Reasoning, Retrieval and Generation use task["prompt"].
    # System 1 uses task["turns"] and task["choices"] directly.
    # Example for a ranker: return {"scores": rank(task["turns"], task["choices"])}
    return demo.predict(task)


def agent(task, call):
    # Start fresh for every task. Example first observation: call("records").
    # See task["tools"] for the full protocol. Call finish before returning.
    return demo.agent(task, call)
