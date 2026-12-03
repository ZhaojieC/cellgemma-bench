"""The prompts this package builds are the prompts behind the stored results.

Needs the tokenizer and the small hub files of google/cellgemma-e4b, not the weights and no GPU.
For every question of benchmark/questions.json it rebuilds the prompt and compares the number of
tokens and the perturbation text with what the stored result recorded.

    python tests/test_prompts.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from cgread import read  # noqa: E402
from cgread.model import Reader, build_prompt  # noqa: E402

reader = Reader(tokenizer_only=True)
spec = json.load(open(os.path.join(HERE, "benchmark", "questions.json")))
bad = 0
for q in spec["questions"]:
    stored = read.load(os.path.join(HERE, "results", q["set"], q["tag"] + ".json"))
    text = (reader.knockdown(q["target"]) if q["kind"] == "knockdown"
            else reader.cytokine(q["target"]) if q["kind"] == "cytokine" else q["text"])
    base = reader.baseline(q["dataset"], q["baseline"].replace("file:data/", "file:" + HERE + "/data/"))
    n = reader.prompt_tokens(build_prompt(text, base))
    ok = n == stored["prompt_tokens"] and text == stored["perturbation"]
    bad += not ok
    print("%-4s %-30s prompt tokens %5d, stored %5d" % ("ok" if ok else "DIFF", q["tag"], n, stored["prompt_tokens"]))
print("%d of %d prompts identical" % (len(spec["questions"]) - bad, len(spec["questions"])))
sys.exit(1 if bad else 0)
