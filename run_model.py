"""Evaluate a model behind any OpenAI-compatible chat endpoint.

Local model through Ollama (default):
    python run_model.py --model llama3.1 --seeds 5
Hosted endpoint:
    API_KEY=... python run_model.py --base-url https://host/v1 --model NAME

Transcripts and grades are written to results/<model>.jsonl.
"""
import argparse
import json
import os
import pathlib
import re
import urllib.request

from fraud_triage import TASKS, FraudTriageEnv

SYSTEM = ('Reply with exactly one JSON object and nothing else. Either {"tool": "sql", "query": "..."} '
          'or {"tool": "submit", "answer": {...}}.')


def chat(base_url, model, messages):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        json.dumps({"model": model, "messages": messages, "temperature": 0}).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('API_KEY', 'none')}"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["choices"][0]["message"]["content"] or ""


def parse_action(text):
    """Return the first JSON object containing a "tool" key, or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for match in re.finditer(r"\{", text):
        try:
            value, _ = json.JSONDecoder(strict=False).raw_decode(text[match.start():])
        except ValueError:
            continue
        if "tool" in value:
            return value
    return None


def run_episode(base_url, model, task, seed):
    env = FraudTriageEnv()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": env.reset(task, seed)}]
    while True:
        reply = chat(base_url, model, messages)
        obs, _, done, info = env.step(parse_action(reply))
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": obs}]
        if done:
            return {"task": task, "seed": seed, "steps": env.steps, **info, "messages": messages}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--seeds", type=int, default=5)
    args = p.parse_args()
    out = pathlib.Path("results") / (re.sub(r"[^\w.-]", "_", args.model) + ".jsonl")
    out.parent.mkdir(exist_ok=True)
    print("| Task | Mean reward | Solved |\n|---|---|---|")
    with out.open("w") as f:
        for task in TASKS:
            runs = []
            for seed in range(args.seeds):
                runs.append(run_episode(args.base_url, args.model, task, seed))
                f.write(json.dumps(runs[-1]) + "\n")
                f.flush()
            print(f"| {task} | {sum(r['reward'] for r in runs) / len(runs):.2f} | "
                  f"{sum(r['solved'] for r in runs)}/{len(runs)} |", flush=True)


if __name__ == "__main__":
    main()
