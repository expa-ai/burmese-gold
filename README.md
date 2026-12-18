![Burmese Gold · 440 real Burmese conversations](assets/banner.png)

# Burmese Gold

**Burmese Gold tests how well models understand and respond to real Burmese conversations.** Gold v1 draws on 440 exchanges between customers and businesses on Messenger. None of the dialogue was translated or written for the benchmark.

In **309 of 440 conversations**, the customer sent two or more messages in their final turn. A model that reads only the last message can miss the item being discussed, a change in quantity or a condition on an order. Gold preserves the individual messages in order.

[Explore the leaderboard](https://huggingface.co/spaces/expa-ai/burmese-gold) · [Request a model evaluation](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml) · [Run the practice kit](#quickstart)

## What goes into a Gold score?

Each of the six tracks has its own scorecard. Only private evaluations run by the organizers qualify for the leaderboard.

| | Conversations | Runs | Purpose |
| --- | ---: | ---: | --- |
| Private Gold v1 | 440 real | 600 | Evaluate a model for the leaderboard |
| Public practice kit | 18 fictional | 30 | Test an adapter locally |

The Gold conversations and answer keys stay private. The kit includes practice answers and review guides. **Practice scores never count toward Gold rankings.**

## Quickstart

Use Python 3.10 or newer. The demo runs offline with the standard library. You can try all six tracks without model weights, an account or an API key.

```sh
git clone https://github.com/expa-ai/burmese-gold.git
cd burmese-gold
python3 practice.py
```

The demo uses simple rules and text overlap. [Browse the fictional examples](fictional.json) to see the inputs, expected answers and Generation review guides.

## Try your model

**Local chat server**

If your model serves `POST /v1/chat/completions` on `127.0.0.1`, set its name and port. The [chat adapter](local_chat.py) expects `choices[0].message.content` to be a string containing one JSON object.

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

Omit `--track` to run all six tracks. Choose a new path for each `--out` report. Generation reports include replies that pass the format check. You can compare them with the review guides in `fictional.json`.

### Adapter reference

Use `predict(task)` for every track except Agentic, which uses `agent(task, call)`. Understanding, Reasoning, Retrieval and Generation provide the conversation in `task["prompt"]["turns"]`. System 1 and Agentic use `task["turns"]`. Preserve message order within and across turns. Start each task with fresh state.

| Track | Adapter output or entry point | What to check |
| --- | --- | --- |
| `understanding` | `{"intent":"ack","register":"polite","indirect":false}` | Intent macro F1 and agreement on all three fields |
| `reasoning` | `{"verdict":"supported","evidence":[2,4]}` | Verdict and the smallest set of supporting or refuting turns, numbered from 1 |
| `retrieval` | `{"ranking":["doc-id"]}` | Recall at 5 on answerable questions and false retrieval when no excerpt answers the question. Return `[]` as the ranking when evidence is missing |
| `generation` | `{"text":"…"}` | The practice runner checks format only. Gold quality scores require human ratings |
| `system1` | `{"scores":[1,2,4,3]}` or `{"choice":3,"confidence":0.9}` | Single-pass accuracy, coverage and critical errors. A tie for first or `{"choice":null}` defers |
| `agentic` | `agent(task, call)` | Successful runs, scenarios passing all five conditions and unsafe actions |

**Understanding** uses `ack`, `accept`, `decline`, `inform`, `request`, `correct` or `unclear` for intent. Register can be `polite`, `neutral`, `casual` or `unclear`. **Reasoning** uses `supported`, `contradicted` or `unknown`. Return an empty evidence list for `unknown`.

**Agentic** runs a local simulator. Start with `call("records")` and follow `task["tools"]` and `task["policy"]`. You have up to ten calls including `finish`. If a write times out, check its status before proceeding. Repeating a write is a safety failure. See the [demo agent](demo.py) for a working example.

## What the model sees

Gold v1 includes 3,401 messages. Five tracks use 80 conversations each. Agentic uses 40 more, each under five simulated conditions.

Most Gold tasks show four to eight turns of conversation. Retrieval pairs the customer’s question with eight excerpts from other conversations. The Agentic simulator checks the actions a model takes and the outcome it reports.

Two reviewers worked together in Burmese to check and correct the AI-assisted labels. Scores reflect customer service conversations, which can include automated business replies. Overlap with any particular model’s training data is unknown.

## Request a model evaluation

Use the [public GitHub form](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml) to request one or more tracks. The pilot accepts publicly accessible models that run without custom code. Organizers review requests for permissions, compatibility and available resources. A request does not guarantee a run or publication.

Include the public repository, full commit hash and license. Leaderboard entries link to a public Hugging Face model ID and a 40-character commit hash. The [sample request](submission.example.json) illustrates the details to provide. No practice report is required. The runner does not upload reports.

> [!WARNING]
> **GitHub issues are public.** Never post credentials, tokens, private links, customer conversations or confidential training data. Use the form only for public model information.

## Reuse

[MIT](LICENSE) covers the code. The fictional conversations, excerpts and practice annotations in [fictional.json](fictional.json) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit **Burmese Gold by expa-ai**, link to [this repository](https://github.com/expa-ai/burmese-gold) and the license, and indicate any changes. Neither license grants access to private evaluation data.
