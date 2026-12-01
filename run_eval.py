# runs one system on HumanEval and saves one line per problem to results/<method>.jsonl
#
# usage:
#   python run_eval.py single
#   python run_eval.py selfrefine
#   python run_eval.py multi
#   python run_eval.py multi_trust        (ablation: debugger has to trust every test)
#   python run_eval.py multi 10           (only the first 10 problems, to check it works)
#
# if it stops halfway (quota, colab disconnect...) just run the same command again,
# it skips the problems that are already in the results file

import os
import sys
import json
import time
import llm
import agents

if len(sys.argv) < 2:
    print("usage: python run_eval.py single|selfrefine|multi|multi_trust [how_many]")
    exit()
method = sys.argv[1]
limit = 164
if len(sys.argv) > 2:
    limit = int(sys.argv[2])

problems = []
for line in open("data/HumanEval.jsonl"):
    problems.append(json.loads(line))
problems = problems[:limit]

if not os.path.exists("results"):
    os.mkdir("results")
out_path = "results/" + method + ".jsonl"

done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        done.add(json.loads(line)["task_id"])
print("model:", llm.MODEL, "| method:", method, "| already done:", len(done))

n_pass = 0
n_run = 0
for p in problems:
    if p["task_id"] in done:
        continue

    llm.reset_stats()
    t0 = time.time()
    try:
        if method == "multi_trust":
            code, info = agents.multi_agent(p, trust_tests=True)
        else:
            code, info = agents.SYSTEMS[method](p)
    except llm.QuotaGone:
        print()
        print("daily free quota is used up. run the same command tomorrow,")
        print("or with a teammate's key, and it will continue from here.")
        break
    except RuntimeError as e:
        print()
        print("stopped:", e)
        break
    seconds = time.time() - t0

    passed = agents.check_hidden(p, code)
    first_passed = agents.check_hidden(p, info["first_code"])

    row = {
        "task_id": p["task_id"],
        "passed": passed,
        "first_passed": first_passed,
        "calls": llm.stats["calls"],
        "in_tokens": llm.stats["in_tokens"],
        "out_tokens": llm.stats["out_tokens"],
        "seconds": round(seconds, 1),
        "rounds": info["rounds"],
        "model": llm.MODEL,
        "code": code,
    }

    # extra stuff for the multi-agent runs: were the tester's tests right,
    # and were the tests the debugger threw out really wrong?
    if "tests" in info:
        row["n_tests"] = len(info["tests"])
        row["n_tests_correct"] = sum(agents.check_canonical(p, info["tests"]))
        row["n_dropped"] = len(info["dropped"])
        if len(info["dropped"]) > 0:
            ok = agents.check_canonical(p, info["dropped"])
            row["n_dropped_really_wrong"] = ok.count(False)
        else:
            row["n_dropped_really_wrong"] = 0
        row["passed_own_tests"] = info["passed_own_tests"]
        row["tests"] = info["tests"]

    f = open(out_path, "a")
    f.write(json.dumps(row) + "\n")
    f.close()

    n_run += 1
    if passed:
        n_pass += 1
    mark = "PASS" if passed else "fail"
    print("%-14s %s  calls=%d  rounds=%d  %.0fs   (this session: %d/%d)"
          % (p["task_id"], mark, row["calls"], row["rounds"], seconds, n_pass, n_run))

print("saved to", out_path)
