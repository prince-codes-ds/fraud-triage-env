"""Score the scripted policies: python run_baselines.py --seeds 100"""
import argparse

from fraud_triage import TASKS, FraudTriageEnv
from fraud_triage.policies import POLICIES

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=100)
n = parser.parse_args().seeds

print("Mean reward (share fully solved)\n")
print("| Task | " + " | ".join(POLICIES) + " |")
print("|---" * (len(POLICIES) + 1) + "|")
for task in TASKS:
    cells = []
    for policy in POLICIES.values():
        infos = []
        for seed in range(n):
            env = FraudTriageEnv()
            env.reset(task, seed)
            infos.append(policy(env, task)[3])
        cells.append(f"{sum(i['reward'] for i in infos) / n:.2f} ({sum(i['solved'] for i in infos) / n:.0%})")
    print(f"| {task} | " + " | ".join(cells) + " |")
