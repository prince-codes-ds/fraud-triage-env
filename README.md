# fraud-triage-env

A small RL environment where an agent works as a card-fraud analyst. It gets read-only SQL access to a payments database, investigates one written policy, and submits one answer that is graded automatically.

All data is synthetic and generated from a seed. No employer, client or customer data is used. The code needs Python 3.10+ and nothing else.

```python
from fraud_triage import FraudTriageEnv

env = FraudTriageEnv(max_steps=12)
print(env.reset(task="impossible_travel", seed=0))
obs, reward, done, info = env.step({"tool": "sql", "query": "SELECT * FROM countries"})
obs, reward, done, info = env.step({"tool": "submit", "answer": {"customer_ids": ["C1234"]}})
```

## Tasks

Six task families, each with as many variants as there are seeds. A world has about 100 customers and 1,400 transactions.

| Task | What makes it hard |
|---|---|
| `card_testing` | Bursts with no follow-up, a late or declined follow-up, or slow timing are not fraud |
| `account_takeover` | The device must be new, and the purchase must come after the reset and within 48 hours |
| `device_ring` | A household sharing a device looks like a ring until you check addresses |
| `refund_abuse` | Product recalls, low purchase counts and exactly 50% do not count |
| `impossible_travel` | Timestamps are local, so clock times mislead until converted to UTC |
| `takeover_exposure` | Multi-step dollar total: right purchases, right window, net of refunds |

## Grading

Set tasks are scored by F1 against the planted answer key, so a padded list loses precision. `takeover_exposure` is all-or-nothing to the cent. `info["solved"]` is true only for an exact answer.

The answer key is recorded in Python while the world is generated and is never written to the database. A separate SQL solution, written from the policy text, must reproduce it on 200 seeds. That catches both wrong labels and unsolvable tasks.

## Baselines

Mean reward over 100 seeds, with the share fully solved in brackets. Reproduce with `python run_baselines.py --seeds 100`.

| Task | reference | shortcut | flag_all | empty |
|---|---|---|---|---|
| card_testing | 1.00 (100%) | 0.59 (0%) | 0.06 (0%) | 0.00 (0%) |
| account_takeover | 1.00 (100%) | 0.73 (0%) | 0.06 (0%) | 0.00 (0%) |
| device_ring | 1.00 (100%) | 0.73 (0%) | 0.13 (0%) | 0.00 (0%) |
| refund_abuse | 1.00 (100%) | 0.74 (0%) | 0.06 (0%) | 0.00 (0%) |
| impossible_travel | 1.00 (100%) | 0.16 (0%) | 0.05 (0%) | 0.00 (0%) |
| takeover_exposure | 1.00 (100%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) |

`reference` applies the full policy. `shortcut` is a plausible first query that skips one condition. `flag_all` submits every customer.

## How an agent could cheat, and what stops it

| Attempt | Defence |
|---|---|
| Submit every customer | F1 keeps it under 0.25 on every tested world |
| Guess from ID or row order | IDs come from a shuffled pool and rows are shuffled before insertion; ID order is tested |
| Edit the data, attach files, load extensions | A SQLite authorizer allows only reads |
| Hang the grader with a runaway query | Two-second query limit |
| Submit repeatedly to probe the reward | One submission, and the reply never shows the grade |
| Send NaN, booleans or malformed JSON | Scores 0 |

Most of these are covered by the tests: `python -m unittest discover -s tests`.

## Evaluating a model

`run_model.py` works with any OpenAI-compatible endpoint, including a local model through Ollama:

```
python run_model.py --model llama3.1 --seeds 5
```

Full transcripts are saved in `results/`.

## Limitations

- `shortcut` earns partial reward on most set tasks. For training, `solved` may be the better signal.
- Policies are fully spelled out. The environment tests careful execution, not judgement about unclear cases.
- Fraud patterns are planted by rule and are cleaner than real ones.
- The generator is public, so an agent with code execution and the seed could rebuild the answers. Keep evaluation seeds private and give the agent only the SQL tool.

Built with AI assistance.
