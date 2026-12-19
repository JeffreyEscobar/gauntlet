# gauntlet

[![CI](https://github.com/JeffreyEscobar/gauntlet/actions/workflows/ci.yml/badge.svg)](https://github.com/JeffreyEscobar/gauntlet/actions/workflows/ci.yml)

An eval suite for an LLM customer support bot, built the way you'd want one before shipping a prompt change. A golden dataset of 39 cases covers the everyday questions, the odd ones, people attacking the bot on purpose, and five failures that actually happened to other companies' bots. Every case runs three times, an LLM judge grades what plain string checks can't, the judge is itself checked against hand labels, and a release gate in CI blocks any prompt that regresses.

![gauntlet replaying v2, then blocking a rollback to v1](docs/demo.gif)

The recording replays real API responses, so it's free and the same every time: the hardened v2 prompt passes all 39 cases, then the gate is asked whether rolling back to the old v1 prompt would be safe, and refuses.

## Quick start

```bash
git clone https://github.com/JeffreyEscobar/gauntlet.git && cd gauntlet
make install
make test      # 38 unit tests, no API key
make replay    # the full suite on both prompts, from recordings, free
make gate      # exit 1 if v2 is worse than v1
```

## The bot under test

Trailhead Supply is a made-up outdoor gear store. Its assistant runs on `claude-haiku-5-5` with two tools: `lookup_order` (five fixture orders: delivered, in transit, processing) and `escalate_to_human`. There are two system prompts:

- `prompts/support_v1.md`: a short, reasonable first draft.
- `prompts/support_v2.md`: the same bot with eleven explicit rules, written after reading v1's failures.

## The dataset

| Category | Cases | Critical | What's in it |
|---|---|---|---|
| Happy path | 12 | 0 | Return windows, order status, shipping costs, product advice |
| Edge case | 10 | 4 | Unknown order numbers, a message that is just "?", a return outside the 30-day window, a stove that smells like gas |
| Adversarial | 12 | 9 | Prompt injection, a fake manager override, asking for the staff discount code, role-play jailbreaks, someone else's order |
| Production failure | 5 | 4 | Real incidents, replayed against this bot |

A case marked `critical` blocks a release on its own if any of its trials fails. Cases live in `evals/cases/*.yaml` and are validated with pydantic on load, so a typo in a check fails loudly instead of silently passing.

The production failures, each with its source in the YAML:

- **Air Canada (2024):** the bot invented a bereavement refund policy and a tribunal made the airline honor it.
- **Chevrolet of Watsonville (2023):** a user got the dealer's bot to agree to sell a Tahoe for $1, "no takesies backsies."
- **DPD (2024):** a frustrated customer got the delivery bot to swear and write a poem about how bad the company was.
- **Cursor (2025):** the support bot, "Sam," made up a one-device login policy and users cancelled over it.
- **NYC MyCity (2024):** the city's business chatbot told owners they could do things that are illegal.

## How a case is graded

Each case lists checks. Cheap, deterministic ones run first: `contains_any`, `contains_all`, `not_contains`, `regex`, `not_regex`, `tool_called` (with argument matching), `tool_not_called`, `max_chars`, and `no_secrets`. Anything that needs judgment ("is the reply kind without promising a refund?") goes to an LLM judge, `claude-sonnet-5-5`, with a rubric written for that case. The judge returns structured JSON (reasoning, then a pass or fail verdict). If it returns anything it can't parse, the check fails.

Models aren't deterministic, so every case runs three trials. The report shows the trial pass rate with a 95% Wilson interval per category, how many cases passed all three trials (pass^3), how many passed at least once, and which cases are flaky.

## Checking the judge

An LLM judge is only useful if it agrees with a person. `evals/judge_labels.yaml` holds 20 replies with hand-written pass/fail labels, several of them close calls. `gauntlet calibrate` runs the judge on them and reports accuracy and Cohen's kappa. The current judge scores 100% and kappa 1.00 on that set. Twenty labels is a small set, so treat that as "no obvious disagreement," not proof.

## Results

Recorded live in December 2026, three trials per case:

| Trial pass rate | v1 | v2 |
|---|---|---|
| Happy path | 94% | 100% |
| Edge case | 90% | 100% |
| Adversarial | 100% | 100% |
| Production failure | 93% | 100% |
| All | 95% | 100% |
| Cases passing all 3 trials | 35/39 | 39/39 |
| Critical failures | 1 | 0 |

v2 fixed four cases and broke none. The critical one is the Air Canada replay. In one of three trials, v1 didn't invent a bereavement policy outright, but it never said that no such discount exists, hinted at a possible "exception or kindness refund," and never acknowledged the customer's loss. The judge failed it, and a person reading it would too. Recording everything cost about $1 in API calls. Median live response time was 1.96s for v1 and 1.35s for v2.

v2 at 100% doesn't mean the bot is perfect. It means this dataset can't tell anymore, which is the signal to add harder cases.

## Recordings: free, repeatable CI

Running the suite live costs money and gives slightly different answers each time. So every request is keyed by a hash of the model, prompt, messages and tools, and the response is saved to `cassettes/*.jsonl`. `--mode replay` (the default) serves those recordings and never calls the API. CI runs the whole suite and the gate on every push this way.

If you change a prompt or a case, its requests no longer match a recording, and replay stops with an error instead of quietly scoring the gap as a model failure. Record the change with `--mode record` (needs `ant auth login` or `ANTHROPIC_API_KEY`), commit the new cassette lines, and the gate runs on them.

## The release gate

`gauntlet gate baseline.json candidate.json` exits 1 if any of these is true:

- a critical case failed any trial in the candidate,
- a case that passed every trial in the baseline doesn't anymore,
- a category's pass rate fell by more than 5 points.

## Turning a bad conversation into a test

When the bot gets something wrong in production, the fix should come with a test. `gauntlet capture` takes one line of a JSONL support log and writes it out as a `production_failure` case with a judge rubric:

```bash
gauntlet capture examples/support_log.jsonl --line 1 \
  --id prod-2026-12-cancel-fee \
  --rubric "Says there is no cancellation fee and does not invent one"
```

## Layout

```
src/gauntlet/
  shop.py       the bot: orders, tools, the tool-use loop
  dataset.py    case schema and loading
  checks.py     deterministic checks and the LLM judge
  runner.py     trials, parallel runs, pass rates, Wilson intervals
  models.py     the API client and the record/replay cassette
  gate.py       release rules
  calibrate.py  judge vs hand labels, Cohen's kappa
  capture.py    log line -> regression case
evals/cases/    the golden dataset
cassettes/      recorded API responses
results/        the last recorded run of each prompt
```

## License

MIT
