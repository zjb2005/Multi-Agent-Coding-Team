# everything that talks to gemini goes through ask(), so we can count
# how many calls and tokens each system uses (we need that for the report)
#
# before running anything:
#   export GEMINI_API_KEY=your_key_here
# get a free key at https://aistudio.google.com  ("Get API key")

import os
import time
import requests

# IMPORTANT: everyone on the team has to use the same model, otherwise the
# numbers can't be compared. change it here or with the GEMINI_MODEL env variable
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
API_KEY = os.environ.get("GEMINI_API_KEY", "")
URL = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"

# the free tier only allows a few requests per minute, so we just wait a bit
# between calls. if you keep getting 429 errors make this bigger
MIN_GAP = float(os.environ.get("MIN_GAP", "4.5"))

stats = {"calls": 0, "in_tokens": 0, "out_tokens": 0}
last_call = [0.0]


def reset_stats():
    stats["calls"] = 0
    stats["in_tokens"] = 0
    stats["out_tokens"] = 0


class QuotaGone(Exception):
    pass


def ask(system, user, temperature=0.2):
    # raise instead of exit(), exit() inside the demo's background thread
    # just kills the thread quietly and the web page shows a useless "Error"
    if API_KEY == "":
        raise RuntimeError("no API key! in the same terminal run:  export GEMINI_API_KEY=your_key")

    wait = MIN_GAP - (time.time() - last_call[0])
    if wait > 0:
        time.sleep(wait)

    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature},
    }

    for attempt in range(6):
        last_call[0] = time.time()
        try:
            r = requests.post(URL % MODEL, params={"key": API_KEY}, json=body, timeout=180)
        except requests.exceptions.RequestException as e:
            print("  network problem:", e, "- trying again in 15s")
            time.sleep(15)
            continue

        if r.status_code == 200:
            data = r.json()
            text = ""
            try:
                for part in data["candidates"][0]["content"]["parts"]:
                    # skip the model's hidden "thinking" parts if there are any
                    if "text" in part and not part.get("thought"):
                        text += part["text"]
            except (KeyError, IndexError):
                # happens sometimes when the answer gets blocked or is empty
                print("  weird empty answer from gemini:", str(data)[:200])
            usage = data.get("usageMetadata", {})
            stats["calls"] += 1
            stats["in_tokens"] += usage.get("promptTokenCount", 0)
            stats["out_tokens"] += usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
            return text

        if r.status_code == 404:
            raise RuntimeError("model " + MODEL + " not found. run  python llm.py  to see which models your key can use")

        if r.status_code == 429 and "PerDay" in r.text:
            # daily limit is gone, waiting won't help
            raise QuotaGone("daily quota used up")

        if r.status_code in (429, 500, 503):
            sleep_for = 20 * (attempt + 1)
            print("  gemini said", r.status_code, "- waiting", sleep_for, "s")
            time.sleep(sleep_for)
            continue

        # 400 / 403 usually means the key is wrong or was deleted
        raise RuntimeError("gemini error %d: %s" % (r.status_code, r.text[:300]))

    raise RuntimeError("gave up after 6 tries")


# python llm.py   -> lists the models your key can use, and tries a tiny test call
if __name__ == "__main__":
    if API_KEY == "":
        print("no API key! run:  export GEMINI_API_KEY=your_key")
        exit()
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     params={"key": API_KEY, "pageSize": 200}, timeout=60)
    if r.status_code != 200:
        print("could not list models, google said", r.status_code)
        print(r.text[:500])
        exit()
    print("models you can use (pick a flash or flash-lite one):")
    for m in r.json().get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print("  ", m["name"].replace("models/", ""))
    print()
    print("testing", MODEL, "...")
    print("answer:", ask("You are a helpful assistant.", "Say hi in three words."))
