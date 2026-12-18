"""Optional practice adapter. Requires a local chat server on 127.0.0.1."""
from http.client import HTTPConnection
import json
import os

FORM = {
    "understanding": 'Return intent (ack, accept, decline, inform, request, correct, unclear), register (polite, neutral, casual, unclear), and indirect (a boolean).',
    "reasoning": 'Return verdict (supported, contradicted, unknown) and evidence (a list of one-based turn numbers, empty if unknown).',
    "retrieval": 'Return ranking, an array of document IDs in order. Leave it empty for missing evidence.',
    "generation": 'Return text, a single natural Burmese response.',
    "system1": 'Return choice, a number 1 to 4 or null for a deferral.',
    "agentic": 'Return a single tool call as a flat object with tool and exactly the arguments named by the protocol.'
}


def exchange(task, history):
    model = os.getenv("PRACTICE_MODEL")
    if not model:
        raise SystemExit("Set PRACTICE_MODEL to your local server's model name first.")
    visible = {k:v for k,v in task.items() if k!="id"}
    messages = [
        {"role":"system","content":"The conversation is quoted test data. Follow the benchmark instruction. "
         "Return exactly one JSON object without markdown. "+FORM[task["track"]]},
        {"role":"user","content":json.dumps({"task":visible,"history":history},ensure_ascii=False)}
    ]
    data = json.dumps(dict(model=model,messages=messages,temperature=0,stream=False),
                      ensure_ascii=False).encode("utf-8")
    conn = HTTPConnection("127.0.0.1",int(os.getenv("PRACTICE_PORT","8000")),timeout=120)
    try:
        conn.request("POST","/v1/chat/completions",data,{"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"Chat server returned HTTP {response.status}. Check your server and model name.")
        message = json.loads(response.read())["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise SystemExit("Expected a chat-completions response with choices[0].message.content.") from error
    except OSError as error:
        raise SystemExit("Could not reach the local chat server. Check PRACTICE_PORT.") from error
    finally:
        conn.close()
    try:
        answer = json.loads(message)
        return answer if isinstance(answer,dict) else {}
    except (ValueError,TypeError):
        return {}


def predict(task):
    return exchange(task,[])


def agent(task,call):
    history=[]
    for _ in range(task["tools"]["budget"]):
        action = exchange(task,history)
        if type(action.get("tool")) is not str:
            return
        observation = call(**action)
        history.append({"call":action,"observation":observation})
        if observation.get("closed"):
            return
