![Burmese Gold](assets/banner.png)

# Burmese Gold

How much does a model understand from a Burmese conversation? In two practice examples, the customer ends with the same words, **ဟုတ်ကဲ့ရှင့်။** After a dispatch update, that means “Got it.” After an offer to include candles with a cake, it means “Yes, please.” The earlier turns change the answer.

[Explore the Hugging Face Space](https://huggingface.co/spaces/expa-ai/burmese-gold) · [Run the practice kit](#quickstart) · [Request a model evaluation](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml)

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

## Practice and private evaluation

| | Conversations | Runs |
| --- | ---: | ---: |
| Public practice kit | 18 | 30 |
| Private historical evaluation set | 440 | 600 |

Each Agentic conversation runs under five conditions. The private set has 80 conversations on each of the first five tracks and 40 Agentic scenarios. Those 40 scenarios account for 200 runs. The historical conversations and answer keys stay private. Overlap with model training data is unknown.

## Request a model evaluation

**Pilot status** · We collect expressions of interest through [GitHub issues](https://github.com/expa-ai/burmese-gold/issues/new?template=evaluation.yml). Each request is reviewed manually for permissions, compatibility and available resources. A request does not guarantee a run, a timeline or publication.

Only publicly accessible models at a fixed revision are eligible. Link the public repository, pin the full commit hash, choose the tracks and state the relevant permissions. The pilot accepts no uploads and does not run requester-supplied code. Local practice reports stay on your machine.

> [!WARNING]
> **GitHub issues are public.** Never post credentials, tokens, private links, customer conversations or confidential training data. Use the form only for public model information.

## Reuse

[MIT](LICENSE) covers the code. The fictional conversations, excerpts and practice annotations in [fictional.json](fictional.json) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit **Burmese Gold by expa-ai**, link to [this repository](https://github.com/expa-ai/burmese-gold) and the license, and indicate any changes. Neither license grants access to private evaluation data.
