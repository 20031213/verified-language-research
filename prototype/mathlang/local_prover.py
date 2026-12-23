"""Loopback llama.cpp provider for fixed-statement proof generation."""
import hashlib
import json
import re
import urllib.request

from .autoformalize import Candidate


class LocalProver:
    def __init__(self, port=18080, model="local-prover", timeout_sec=3600,
                 max_tokens=16384, seed=101):
        self.url = f"http://127.0.0.1:{int(port)}/v1/chat/completions"
        self.name = model
        self.seed = seed
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0}
        self.client = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect())

    def generate(self, problem, diagnostics=()):
        self.last_finish_reason = None
        decl = problem["formal_statement"].strip()
        target = ("Complete the following Lean 4 code. Return only one Lean code block "
                  "with the exact declaration and a complete proof. No sorry or admit.\n"
                  + problem["informal_statement"] + "\n```lean\nimport Mathlib\n\n"
                  + decl + "\n  sorry\n```")
        if "repair_skeleton" in problem:
            skeleton = problem["repair_skeleton"]
            target = ("Fill the Lean 4 proof hole. Preserve the given code outside it. "
                      "Return just one lean code block with the full theorem. "
                      "No sorry or admit.\n" + problem["informal_statement"]
                      + "\n```lean\n" + skeleton + "\n```")
        context = []
        if problem.get("previous"):
            context.append("Failed Lean 4 attempt:\n```lean\n" + problem["previous"] + "\n```")
        if diagnostics:
            context.append("Feedback:\n" + "\n".join(diagnostics))
        if context:
            context.append("Replace the failing steps. Do not repeat the failed proof. "
                           "No explanation, headings or comments. Stop after the closing fence.")
        prompt = "\n\n".join([*context, target])
        messages = [{"role": "user", "content": prompt}]
        data = dict(model=self.name, messages=messages, max_tokens=min(self.max_tokens, problem.get("max_tokens", self.max_tokens)),
                    temperature=0.7, top_p=1.0, seed=problem.get("seed", self.seed))
        self.last_prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
        req = urllib.request.Request(self.url, json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
        with self.client.open(req, timeout=self.timeout_sec) as response:
            result = json.load(response)
        for key in self.usage_totals:
            self.usage_totals[key] += result["usage"][key]
        choice = result["choices"][0]
        self.last_finish_reason = choice["finish_reason"]
        raw = choice["message"]["content"]
        blocks = re.findall(r"```(?:lean4?)?\s*\n(.*?)```", raw, re.S)
        source = blocks[0].strip() if len(blocks) == 1 else raw.strip()
        if source.startswith("theorem "):
            source = "import Mathlib\n\n" + source
        return Candidate(source, None, self.name, notes=[json.dumps(
            {"request": data, "response": result}, ensure_ascii=False)])


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None
