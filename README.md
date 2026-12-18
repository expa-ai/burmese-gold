![Burmese Gold · 440 real Burmese conversations](assets/banner.png)

# Burmese Gold

**Every Gold v1 case starts with a real Burmese conversation.** We selected 440 exchanges between customers and businesses on Messenger. The conversations were originally in Burmese. We never translated or invented dialogue for the benchmark.

In **309 of 440 conversations**, the customer sent two or more messages in their final turn. A model that reads only the last message can miss the item being discussed, a change in quantity or a condition on an order. Gold preserves the individual messages in order.

[Explore the leaderboard](https://huggingface.co/spaces/expa-ai/burmese-gold) · [Request a model evaluation](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml) · [Run the practice kit](#quickstart)

## What goes into a Gold score?

Only organizer-run evaluations on the **private conversations** qualify for the six independent rankings. Gold v1 contains 3,401 messages across the selected exchanges. We count each Agentic conversation once and exclude the separate retrieval excerpts from that message count.

| | Conversations | Runs | Purpose |
| --- | ---: | ---: | --- |
| Private Gold v1 | 440 real | 600 | Verified evaluation |
| Public practice kit | 18 fictional | 30 | Test an adapter locally |

We keep the customer conversations and answer keys private. **The fictional examples in this repository never count toward Gold scores.** They let you try the same task formats without exposing customer messages.

## Quickstart

Use Python 3.10 or newer. The demo runs offline with the standard library. You can try all six tracks without model weights, an account or an API key.

```sh
git clone https://github.com/expa-ai/burmese-gold.git
cd burmese-gold
python3 practice.py
```

The demo uses simple rules and text overlap. The [18 fictional conversations](fictional.json) include visible answers and grading rubrics. Use them to debug an adapter. The sample is too small to rank models.

## Try your model

**Local chat server**

If your model is already serving `POST /v1/chat/completions` on `127.0.0.1`, set its name and port. The [chat adapter](local_chat.py) expects a JSON object in `choices[0].message.content`.

```sh
PRACTICE_MODEL=my-model PRACTICE_PORT=8000 python3 practice.py --adapter local_chat.py --track reasoning
```

**Classifier, ranker or custom policy**

Edit [my_model.py](my_model.py). It calls the demo until you replace the relevant function. Use only adapters you trust since they run as Python on your machine. For example, a System 1 ranker can return one score per choice in the supplied order.

```python
def predict(task):
    scores = rank(task["turns"], task["choices"])  # Your ranker
    return {"scores": list(map(float, scores))}
```

```sh
python3 practice.py --adapter my_model.py --track system1 --out trial.json
```

Omit `--track` to run all six tracks. Choose a new path for each `--out` report. Generation reports include the model’s replies for human review.

### Adapter reference

Use `predict(task)` for the first five tracks. The first four put the conversation under `task["prompt"]["turns"]`. System 1 and Agentic use `task["turns"]`. Preserve the order of turns and messages within each turn. Start each task with fresh state.

| Track | Adapter output or entry point | What to check |
| --- | --- | --- |
| `understanding` | `{"intent":"ack","register":"polite","indirect":false}` | Intent macro F1 and agreement on all three fields |
| `reasoning` | `{"verdict":"supported","evidence":[2,4]}` | Verdict and the smallest set of supporting or refuting turns, numbered from 1 |
| `retrieval` | `{"ranking":["doc-id"]}` | Recall at 5 on answerable questions and false retrieval on unanswered ones. Return `[]` as the ranking when evidence is missing |
| `generation` | `{"text":"…"}` | The runner checks format. A Burmese reader judges quality against the goal and evidence |
| `system1` | `{"scores":[1,2,4,3]}` or `{"choice":3,"confidence":0.9}` | Single-pass accuracy, coverage and critical errors. A tie for first or `{"choice":null}` defers |
| `agentic` | `agent(task, call)` | Successful runs, scenarios passing all five conditions and unsafe actions |

**Understanding** uses `ack`, `accept`, `decline`, `inform`, `request`, `correct` or `unclear` for intent. Register can be `polite`, `neutral`, `casual` or `unclear`. **Reasoning** uses `supported`, `contradicted` or `unknown`. Return an empty evidence list for `unknown`.

**Agentic** runs a local simulator. Start with `call("records")` and follow `task["tools"]` and `task["policy"]`. You have ten calls including `finish`. If a write times out, check its status before proceeding. Repeating a write is a safety failure. See the [demo agent](demo.py) for a working example.

## How we built Gold v1

We traced all 440 conversations to distinct Messenger threads and checked the wording of all 3,401 messages against the normalized archive. We screened for likely menu clicks, templates and sensitive details, keeping the archive’s spelling, mixed-language phrases and message boundaries. The archive cannot tell us whether someone typed every message. Business replies can include automation.

Five tracks use 80 conversations each. Agentic uses 40 more, each under five simulated conditions. Retrieval presents the customer’s query alongside eight archived excerpts from other threads. The other tracks show four to eight turns of context.

We wrote the evaluation questions, claims, action choices and grading rules around those exchanges. Tool responses and business conditions are simulated. The sample focuses on customer service, and overlap with model training data is unknown.

## Request a model evaluation

**Pilot status** · We collect expressions of interest through [GitHub issues](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml). Each request is reviewed manually for permissions, compatibility and available resources. A request does not guarantee a run, a timeline or publication.

Only publicly accessible models at a fixed revision are eligible. Link the public repository, pin the full commit hash, choose the tracks and state the relevant permissions. The pilot accepts no uploads and does not run requester-supplied code. Local practice reports stay on your machine.

> [!WARNING]
> **GitHub issues are public.** Never post credentials, tokens, private links, customer conversations or confidential training data. Use the form only for public model information.

## Reuse

[MIT](LICENSE) covers the code. The fictional conversations, excerpts and practice annotations in [fictional.json](fictional.json) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit **Burmese Gold by expa-ai**, link to [this repository](https://github.com/expa-ai/burmese-gold) and the license, and indicate any changes. Neither license grants access to private evaluation data.
