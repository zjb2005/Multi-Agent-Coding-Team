# reads results/*.jsonl, prints the tables for the report and makes the plots
#
#   python analyze.py
#
# only problems that EVERY method finished are counted, so it's a fair comparison

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["single", "selfrefine", "multi_trust", "multi"]
NAMES = {
    "single": "Single agent",
    "selfrefine": "Self-refine",
    "multi_trust": "Multi-agent (trust tests)",
    "multi": "Multi-agent (full)",
}

data = {}
for m in ORDER:
    path = "results/" + m + ".jsonl"
    if not os.path.exists(path):
        continue
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["task_id"]] = r
    data[m] = rows

methods = [m for m in ORDER if m in data]
if len(methods) == 0:
    print("no results yet, run run_eval.py first")
    exit()

common = None
for m in methods:
    ids = set(data[m].keys())
    if common is None:
        common = ids
    else:
        common = common & ids
common = sorted(common, key=lambda t: int(t.split("/")[1]))
N = len(common)

out = []
def say(s=""):
    print(s)
    out.append(s)

models = set()
for m in methods:
    for t in common:
        models.add(data[m][t]["model"])
say("problems finished by every method: %d   model(s): %s" % (N, ", ".join(models)))
if len(models) > 1:
    say("WARNING: different models were used, the comparison is not fair!")
say()

# ---------- main table ----------
say("%-27s %8s %8s %9s %10s %9s" % ("method", "solved", "pass@1", "calls", "tokens", "seconds"))
summary = {}
for m in methods:
    solved = 0
    calls = 0
    tokens = 0
    secs = 0
    for t in common:
        r = data[m][t]
        if r["passed"]:
            solved += 1
        calls += r["calls"]
        tokens += r["in_tokens"] + r["out_tokens"]
        secs += r["seconds"]
    summary[m] = {"pass": solved / N, "calls": calls / N, "tokens": tokens / N, "secs": secs / N, "solved": solved}
    say("%-27s %4d/%-3d %7.1f%% %9.2f %10.0f %9.1f"
        % (NAMES[m], solved, N, 100.0 * solved / N, calls / N, tokens / N, secs / N))
say("(calls, tokens and seconds are averages per problem)")
say()

# ---------- did the extra rounds help or hurt? ----------
say("effect of the extra rounds (first draft -> final answer):")
say("%-27s %14s %8s %8s %16s" % ("method", "first draft ok", "fixed", "broken", "final"))
change = {}
for m in methods:
    if m == "single":
        continue
    first = 0
    fixed = 0
    broken = 0
    for t in common:
        r = data[m][t]
        if r["first_passed"]:
            first += 1
        if not r["first_passed"] and r["passed"]:
            fixed += 1
        if r["first_passed"] and not r["passed"]:
            broken += 1
    change[m] = (fixed, broken)
    say("%-27s %14d %8d %8d %16d" % (NAMES[m], first, fixed, broken, first + fixed - broken))
say()

# ---------- tester and debugger quality ----------
for m in ["multi", "multi_trust"]:
    if m not in data:
        continue
    n_tests = 0
    n_good = 0
    probs_with_bad_test = 0
    n_dropped = 0
    n_dropped_wrong = 0
    own_pass = 0
    own_pass_hidden_fail = 0
    for t in common:
        r = data[m][t]
        n_tests += r.get("n_tests", 0)
        n_good += r.get("n_tests_correct", 0)
        if r.get("n_tests_correct", 0) < r.get("n_tests", 0):
            probs_with_bad_test += 1
        n_dropped += r.get("n_dropped", 0)
        n_dropped_wrong += r.get("n_dropped_really_wrong", 0)
        if r.get("passed_own_tests"):
            own_pass += 1
            if not r["passed"]:
                own_pass_hidden_fail += 1
    say(NAMES[m] + ":")
    say("  tester wrote %d tests, %d of them (%.1f%%) are correct (checked on the official solution)"
        % (n_tests, n_good, 100.0 * n_good / max(n_tests, 1)))
    say("  problems with at least one wrong test: %d / %d" % (probs_with_bad_test, N))
    if m == "multi":
        say("  debugger threw out %d tests, %d of them were really wrong (precision %.1f%%)"
            % (n_dropped, n_dropped_wrong, 100.0 * n_dropped_wrong / max(n_dropped, 1)))
    say("  code passed all its own tests on %d problems, but still failed the hidden tests on %d of those"
        % (own_pass, own_pass_hidden_fail))
    say()

# ---------- which problems are different ----------
if "single" in data and "multi" in data:
    only_multi = []
    only_single = []
    for t in common:
        a = data["single"][t]["passed"]
        b = data["multi"][t]["passed"]
        if b and not a:
            only_multi.append(t)
        if a and not b:
            only_single.append(t)
    say("solved by multi-agent but not single agent (%d): %s" % (len(only_multi), ", ".join(only_multi)))
    say("solved by single agent but not multi-agent (%d): %s" % (len(only_single), ", ".join(only_single)))
    say()

never = []
for t in common:
    ok = False
    for m in methods:
        if data[m][t]["passed"]:
            ok = True
    if not ok:
        never.append(t)
say("no method solved these (%d): %s" % (len(never), ", ".join(never)))

f = open("results/summary.txt", "w")
f.write("\n".join(out) + "\n")
f.close()
print()
print("saved results/summary.txt")

# ---------- plots ----------
labels = [NAMES[m].replace(" (", "\n(") for m in methods]
colors = ["#9e9e9e", "#64b5f6", "#ffb74d", "#43a047"][:len(methods)]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
vals = [100 * summary[m]["pass"] for m in methods]
ax[0].bar(range(len(methods)), vals, color=colors)
for i in range(len(vals)):
    ax[0].text(i, vals[i] + 0.5, "%.1f" % vals[i], ha="center", fontsize=9)
ax[0].set_xticks(range(len(methods)))
ax[0].set_xticklabels(labels, fontsize=8)
ax[0].set_ylabel("pass@1 on HumanEval (%)")
ax[0].set_ylim(min(vals) - 10, 100)
ax[0].set_title("accuracy")

vals = [summary[m]["calls"] for m in methods]
ax[1].bar(range(len(methods)), vals, color=colors)
for i in range(len(vals)):
    ax[1].text(i, vals[i] + 0.05, "%.2f" % vals[i], ha="center", fontsize=9)
ax[1].set_xticks(range(len(methods)))
ax[1].set_xticklabels(labels, fontsize=8)
ax[1].set_ylabel("LLM calls per problem")
ax[1].set_title("cost")
plt.tight_layout()
plt.savefig("results/main_results.png", dpi=150)
plt.close()

if len(change) > 0:
    ms = [m for m in methods if m in change]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = list(range(len(ms)))
    ax.bar([i - 0.2 for i in x], [change[m][0] for m in ms], 0.4, label="fixed (wrong -> right)", color="#43a047")
    ax.bar([i + 0.2 for i in x], [change[m][1] for m in ms], 0.4, label="broken (right -> wrong)", color="#e53935")
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m].replace(" (", "\n(") for m in ms], fontsize=8)
    ax.set_ylabel("number of problems")
    ax.set_title("what the extra rounds did to the first draft")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/fixed_vs_broken.png", dpi=150)
    plt.close()

if "multi" in data:
    rounds = [0, 0, 0, 0]
    rounds_pass = [0, 0, 0, 0]
    for t in common:
        r = data["multi"][t]
        k = min(r["rounds"], 3)
        rounds[k] += 1
        if r["passed"]:
            rounds_pass[k] += 1
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(range(4), rounds, color="#90caf9", label="problems")
    ax.bar(range(4), rounds_pass, color="#1e88e5", label="of those, solved")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_xlabel("debugger rounds used")
    ax.set_ylabel("number of problems")
    ax.set_title("multi-agent: how many debugging rounds")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/debug_rounds.png", dpi=150)
    plt.close()

print("saved plots in results/")
