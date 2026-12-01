# the agents and the three systems we compare
#
#   single_agent   one coder, one try                    (baseline 1)
#   self_refine    one coder that reviews its own code    (baseline 2)
#   multi_agent    coder + tester + debugger, and we actually run the tests  (ours)
#
# multi_agent(trust_tests=True) is the ablation where the debugger has to
# believe every test, even when the tester got it wrong

import re
import os
import sys
import subprocess
import tempfile
import llm

MAX_ROUNDS = 3      # how many times the debugger (or self-review) gets to try

CODER_SYS = """You are the Coder on a small software team.
You get a Python function signature with a docstring. Write a correct implementation.
Return the complete function (plus any imports it needs) in ONE ```python code block.
Do not write tests or explanations."""

TESTER_SYS = """You are the Tester on a small software team.
You get a Python function signature with a docstring. You will NOT see the code.
Write 6 to 8 test cases as single-line assert statements that call the function by its name,
for example:  assert add(2, 3) == 5
Cover the examples in the docstring, normal cases, and edge cases (empty input, zero,
negative numbers, one element, ...). Only write a test if you are sure the expected
value is what the docstring asks for. Work out every expected value carefully.
Put all the asserts in ONE ```python code block, one per line, nothing else."""

DEBUGGER_SYS = """You are the Debugger on a small software team.
The Coder's function failed some of the Tester's tests. Remember the Tester never saw
the code and can make mistakes too, so a failing test is not always the code's fault.
For every failing test, read the docstring and decide who is right.
Answer in exactly this format:
WRONG_TESTS: <numbers of the failing tests that are themselves wrong, comma separated, or none>
Then, if the code needs changes, give the complete fixed function in ONE ```python code block.
If the code is already correct and only tests were wrong, do not include any code."""

DEBUGGER_TRUST_SYS = """You are the Debugger on a small software team.
The Coder's function failed some of the Tester's tests. The tests are always correct.
Fix the code so that all the tests pass.
Answer in exactly this format:
WRONG_TESTS: none
Then the complete fixed function in ONE ```python code block."""

REVIEW_SYS = """You wrote the Python function below for the given specification.
Review it carefully for bugs and edge cases the docstring asks for.
If it is correct, reply with exactly: LGTM
Otherwise reply with the complete fixed function in ONE ```python code block."""


def nothing(who, text):
    pass


# ---------------- small helpers ----------------

def extract_code(text):
    # grab what's inside the first ```python block. if there isn't one,
    # try any ``` block, and if that fails too just use the whole reply
    m = re.search(r"```python\s*\n(.*?)```", text, re.S)
    if m is None:
        m = re.search(r"```\s*\n(.*?)```", text, re.S)
    if m is None:
        return text.strip()
    return m.group(1).strip()


def has_code_block(text):
    return "```" in text


def extract_tests(text):
    code = extract_code(text)
    tests = []
    for line in code.split("\n"):
        line = line.strip()
        # only one-line asserts, multi line ones are more trouble than they're worth.
        # compile() catches lines that got cut in half, otherwise one broken
        # test would crash the whole test file
        if not line.startswith("assert "):
            continue
        try:
            compile(line, "test", "exec")
        except SyntaxError:
            continue
        tests.append(line)
    return tests[:8]


def parse_wrong_tests(text):
    m = re.search(r"WRONG_TESTS:\s*(.*)", text)
    if m is None:
        return []
    nums = []
    for x in re.findall(r"\d+", m.group(1)):
        nums.append(int(x))
    return nums


def run_python(source, timeout):
    # write the program to a temp file and run it in a separate python process,
    # so an infinite loop or a crash in model code can't take down our script
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    f.write(source)
    f.close()
    try:
        p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=timeout)
        out, err, ok, timed_out = p.stdout, p.stderr, p.returncode == 0, False
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ""
        err, ok, timed_out = "", False, True
    os.remove(f.name)
    return out, err, ok, timed_out


def run_tests(prompt, code, tests, timeout=10):
    # runs every test on its own so one failure doesn't hide the others.
    # returns a list of (passed, message) with one entry per test.
    # the prompt goes first because some problems have helper functions in it
    src = prompt + "\n\n" + code + "\n\n"
    for i, t in enumerate(tests):
        left = t[len("assert "):].split(" == ")[0]
        src += "try:\n"
        src += "    " + t + "\n"
        src += "    print('@@PASS %d')\n" % i
        src += "except Exception as e:\n"
        src += "    try:\n"
        src += "        got = repr(" + left + ")\n"
        src += "    except Exception as e2:\n"
        src += "        got = 'error: ' + type(e2).__name__ + ': ' + str(e2)\n"
        src += "    print('@@FAIL %d', got[:200])\n" % i

    out, err, ok, timed_out = run_python(src, timeout)

    results = []
    for i in range(len(tests)):
        results.append((False, "did not run"))
    for line in out.split("\n"):
        if line.startswith("@@PASS "):
            i = int(line.split()[1])
            results[i] = (True, "")
        elif line.startswith("@@FAIL "):
            parts = line.split(" ", 2)
            results[int(parts[1])] = (False, "got " + (parts[2] if len(parts) > 2 else "?"))

    if timed_out:
        for i in range(len(results)):
            if results[i][1] == "did not run":
                results[i] = (False, "timed out (infinite loop?)")
    elif err.strip() != "" and len(out.strip()) == 0:
        # the code didn't even load, e.g. a syntax error
        msg = err.strip().split("\n")[-1]
        for i in range(len(results)):
            results[i] = (False, "crashed before running: " + msg[:200])
    return results


def check_hidden(problem, code, timeout=15):
    # the real HumanEval tests. the agents never see these.
    src = problem["prompt"] + "\n\n" + code + "\n\n" + problem["test"] + "\n"
    src += "check(" + problem["entry_point"] + ")\n"
    out, err, ok, timed_out = run_python(src, timeout)
    return ok


def check_canonical(problem, tests):
    # runs the tester's tests on the official solution.
    # if the official solution fails a test then the TEST was wrong.
    # we only use this afterwards for the analysis, the agents never see it
    canon = problem["prompt"] + problem["canonical_solution"]
    results = run_tests("", canon, tests)
    good = []
    for r in results:
        good.append(r[0])
    return good


# ---------------- the three systems ----------------

def single_agent(problem, log=nothing):
    reply = llm.ask(CODER_SYS, problem["prompt"])
    log("Coder", reply)
    code = extract_code(reply)
    return code, {"first_code": code, "rounds": 0}


def self_refine(problem, log=nothing):
    reply = llm.ask(CODER_SYS, problem["prompt"])
    log("Coder", reply)
    code = extract_code(reply)
    first = code
    rounds = 0
    for r in range(MAX_ROUNDS):
        msg = "Specification:\n" + problem["prompt"] + "\n\nYour code:\n```python\n" + code + "\n```"
        reply = llm.ask(REVIEW_SYS, msg)
        rounds += 1
        log("Coder (reviewing own code)", reply)
        if not has_code_block(reply):
            break    # it said LGTM
        code = extract_code(reply)
    return code, {"first_code": first, "rounds": rounds}


def multi_agent(problem, log=nothing, trust_tests=False):
    spec = problem["prompt"]

    reply = llm.ask(CODER_SYS, spec)
    log("Coder", reply)
    code = extract_code(reply)
    first = code

    reply = llm.ask(TESTER_SYS, spec, temperature=0.4)
    log("Tester", reply)
    tests = extract_tests(reply)
    all_tests = list(tests)
    dropped = []

    info = {"first_code": first, "rounds": 0, "tests": all_tests, "dropped": dropped,
            "passed_own_tests": False}
    if len(tests) == 0:
        log("System", "the tester didn't give any usable tests, keeping the coder's version")
        return code, info

    for r in range(MAX_ROUNDS + 1):
        results = run_tests(spec, code, tests)
        n_pass = 0
        report = ""
        for i in range(len(tests)):
            if results[i][0]:
                n_pass += 1
            else:
                report += "Test %d: %s\n   -> %s\n" % (i + 1, tests[i], results[i][1])
        log("Test runner", "%d / %d tests pass\n%s" % (n_pass, len(tests), report))

        if n_pass == len(tests):
            info["passed_own_tests"] = True
            break
        if r == MAX_ROUNDS:
            break    # out of debugging rounds, keep what we have

        msg = "Specification:\n" + spec + "\n\nCurrent code:\n```python\n" + code + "\n```\n\n"
        msg += "Failing tests:\n" + report
        if trust_tests:
            reply = llm.ask(DEBUGGER_TRUST_SYS, msg)
        else:
            reply = llm.ask(DEBUGGER_SYS, msg)
        info["rounds"] += 1
        log("Debugger", reply)

        if not trust_tests:
            # throw away the tests the debugger says are wrong.
            # only failing tests count, it isn't allowed to delete passing ones
            wrong = parse_wrong_tests(reply)
            keep = []
            for i in range(len(tests)):
                if (i + 1) in wrong and not results[i][0]:
                    dropped.append(tests[i])
                else:
                    keep.append(tests[i])
            tests = keep

        if has_code_block(reply):
            code = extract_code(reply)

        if len(tests) == 0:
            break

    return code, info


SYSTEMS = {
    "single": single_agent,
    "selfrefine": self_refine,
    "multi": multi_agent,
}
