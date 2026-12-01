# web demo for recitation. shows the agents talking to each other live.
#
#   pip install gradio
#   export GEMINI_API_KEY=your_key
#   python demo.py            -> open http://127.0.0.1:7860
#   python demo.py share      -> public link (use this one on colab)
#
# pick a HumanEval problem or type your own function + docstring.
# for HumanEval problems it also runs the hidden tests at the end.

import sys
import json
import time
import threading
import gradio as gr
import llm
import agents

problems = {}
names = []
for line in open("data/HumanEval.jsonl"):
    p = json.loads(line)
    problems[p["task_id"]] = p
    names.append(p["task_id"])

EXAMPLE_OWN = '''def second_largest(nums: list) -> int:
    """Return the second largest DISTINCT number in the list.
    If there is no such number, return None.
    >>> second_largest([3, 1, 4, 4, 2])
    3
    >>> second_largest([5, 5])
    None
    """
'''

def load_problem(task_id):
    return problems[task_id]["prompt"].strip() + "\n"


def run(spec, task_id, method):
    # figure out the function name from the last "def" in the spec
    entry = None
    for line in spec.split("\n"):
        if line.startswith("def "):
            entry = line[4:].split("(")[0].strip()
    if entry is None:
        yield "Please give a function signature that starts with `def`.", ""
        return

    problem = {"prompt": spec, "entry_point": entry}
    is_humaneval = problems[task_id]["prompt"].strip() == spec.strip()

    messages = []

    def log(who, text):
        messages.append((who, text))

    result = {}

    def work():
        llm.reset_stats()
        t0 = time.time()
        try:
            if method == "Multi-agent (coder + tester + debugger)":
                code, info = agents.multi_agent(problem, log=log)
            elif method == "Self-refine (one agent reviews itself)":
                code, info = agents.self_refine(problem, log=log)
            else:
                code, info = agents.single_agent(problem, log=log)
            result["code"] = code
        except Exception as e:
            result["error"] = str(e)
        except SystemExit:
            result["error"] = "the program tried to exit, check the terminal for the message"
        result["time"] = time.time() - t0

    th = threading.Thread(target=work)
    th.start()

    shown = -1
    while th.is_alive() or shown < len(messages):
        if len(messages) != shown:
            shown = len(messages)
            yield transcript(messages, waiting=th.is_alive()), ""
        time.sleep(0.4)

    if "error" in result or "code" not in result:
        msg = result.get("error", "something went wrong, check the terminal")
        yield transcript(messages, False) + "\n\n**Error:** " + msg, ""
        return

    code = result["code"]
    end = "\n\n---\n**Done** in %.0f s, %d LLM calls, %d tokens." % (
        result["time"], llm.stats["calls"], llm.stats["in_tokens"] + llm.stats["out_tokens"])
    if is_humaneval:
        ok = agents.check_hidden(problems[task_id], code)
        if ok:
            end += "  Hidden HumanEval tests: **PASSED**"
        else:
            end += "  Hidden HumanEval tests: **FAILED**"
    yield transcript(messages, False) + end, code


def transcript(messages, waiting):
    s = ""
    for who, text in messages:
        s += "#### " + who + "\n"
        if who == "Test runner":
            s += "```\n" + text.strip() + "\n```\n\n"
        else:
            s += text.strip() + "\n\n"
    if waiting:
        s += "_thinking..._"
    return s


with gr.Blocks(title="Multi-agent coder") as demo:
    gr.Markdown("# Multi-Agent Coding Team\nCMPSC 448 final project. Model: `%s`" % llm.MODEL)
    if llm.API_KEY == "":
        gr.Markdown("**No API key found.** Stop this program, run `export GEMINI_API_KEY=your_key` "
                    "in the same terminal, then start `python3 demo.py` again.")
    with gr.Row():
        with gr.Column(scale=2):
            task = gr.Dropdown(names, value="HumanEval/0", label="HumanEval problem")
            spec = gr.Code(load_problem("HumanEval/0"), language="python",
                           label="Function to write (edit it or paste your own)")
            own = gr.Button("Use my own example instead")
            method = gr.Radio(["Single agent", "Self-refine (one agent reviews itself)",
                               "Multi-agent (coder + tester + debugger)"],
                              value="Multi-agent (coder + tester + debugger)", label="System")
            go = gr.Button("Run", variant="primary")
            final = gr.Code(language="python", label="Final code")
        with gr.Column(scale=3):
            talk = gr.Markdown("The conversation between the agents will show up here.")

    task.change(load_problem, inputs=task, outputs=spec)
    own.click(lambda: EXAMPLE_OWN, outputs=spec)
    go.click(run, inputs=[spec, task, method], outputs=[talk, final])

if llm.API_KEY == "":
    print("WARNING: GEMINI_API_KEY is not set, the Run button won't work")
share = len(sys.argv) > 1 and sys.argv[1] == "share"
demo.launch(share=share, show_error=True)
