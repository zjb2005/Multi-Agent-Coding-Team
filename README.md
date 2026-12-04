# Multi-Agent Coding Team

CMPSC 448 final project.

Team: Junbo Zhao (team leader, jzz5658@psu.edu), Canyi Chen (cvc6413@psu.edu), Yehe Cui (yfc5461@psu.edu)

## What it does

Three LLM agents work together to write a Python function from its docstring:

- **Coder** writes the function.
- **Tester** writes its own test cases from the docstring. It never sees the code.
- **Test runner** (plain Python, not an LLM) runs the tests and reports what failed and what the code actually returned.
- **Debugger** looks at the failures and decides, test by test, whether the code is wrong or the test is wrong. It throws out tests it thinks are wrong and fixes the code if needed.

The loop repeats up to 3 times. The Tester can make mistakes too, so the Debugger has to
settle disagreements between the code and the tests instead of just trusting the tests.

We compare it against:

| system | what it is |
|---|---|
| `single` | one LLM call, write the function, done |
| `selfrefine` | the same model reviews its own code up to 3 times (no test execution) |
| `multi_trust` | our system, but the Debugger has to believe every test (ablation) |
| `multi` | our full system |

All of them use the same model (`gemini-3.1-flash-lite` by default, change it in `llm.py`).

## Data and metric

[HumanEval](https://github.com/openai/human-eval) (164 Python problems, each with hidden unit tests).
It is already in `data/HumanEval.jsonl`. The agents only see the function signature and docstring.
The hidden tests are only used at the end to grade the final code (pass@1).

We also log how many LLM calls, tokens and seconds each problem took, and for the multi-agent runs:
how many of the Tester's tests were actually correct (we check them against the official solution),
and how many of the tests the Debugger threw out were really wrong.

## Files

- `llm.py` calls Gemini, waits between calls for the free tier limit, counts calls and tokens
- `agents.py` the agent prompts, the test runner and the three systems
- `run_eval.py` runs one system on HumanEval, saves `results/<method>.jsonl`
- `analyze.py` tables and plots for the report (`results/summary.txt` and pngs)
- `demo.py` web page that shows the agents talking, for the in-class demo

## How to run

```
pip install requests matplotlib gradio
export GEMINI_API_KEY=your_key        # free key from https://aistudio.google.com

python run_eval.py multi 5            # quick check on 5 problems
python run_eval.py single
python run_eval.py selfrefine
python run_eval.py multi
python run_eval.py multi_trust
python analyze.py

python demo.py                        # http://127.0.0.1:7860
```

If a run stops (free quota, Colab disconnecting), run the same command again and it
continues where it left off.

Note: this runs code written by an LLM on your machine. It runs in a separate process
with a timeout, but this is not a real sandbox, so running it on Colab is the safest.
