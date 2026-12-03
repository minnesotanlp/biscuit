"""A fake model whose replies depend only on the request, so a run is reproducible call for call."""
import hashlib, json, random
from skydiscover.evaluation.rubric import _LLM_SYSTEM_MESSAGE
from skydiscover.llm.base import LLMResponse
from skydiscover.rubric_evolve import judge as J
from skydiscover.rubric_evolve import proposer as PR

def h(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

def role_of(system):
    return {_LLM_SYSTEM_MESSAGE: "scorer", J.ANCHOR: "judge_anchor", J.JOINT: "judge_joint", J.COMBO: "judge_combo"}.get(
        system, "proposer" if system.startswith(PR.SYSTEM[:200]) else "generator")

def make(trace):
    async def generate(self, system, messages, **kw):
        content = messages[-1]["content"]
        m = self.models_cfg[0]
        role = role_of(system)
        trace.append({"role": role, "model": [m.name, m.api_base, m.max_tokens, m.temperature, m.reasoning_effort,
                      getattr(m, "reasoning_param", None), getattr(m, "omit_temperature", None), getattr(m, "extra_body", None), m.api_key],
                      "system": system, "messages": messages, "kw": {k: v for k, v in kw.items() if k != "semaphore"}})
        k = h(system + content)
        if role == "scorer":
            req = json.loads(content)["requested_criteria"]
            rng = random.Random(content)
            rows = [{"id": c, "evidence": "fake evidence", "actual": rng.random() < 0.7} for c in req]
            return LLMResponse(text=json.dumps({"criteria": rows}), finish_reason="stop")
        if role == "judge_anchor":
            return LLMResponse(text='{"main_problems": "vague", "validity": 5, "specificity": 5, "coverage": 5, "overall": 50}', finish_reason="stop")
        if role == "judge_joint":
            return LLMResponse(text='{"scores": [{"id": "M1", "effect": "ok", "validity": 6, "specificity": 6, "coverage": 6, "overall": 55}]}', finish_reason="stop")
        if role == "judge_combo":
            return LLMResponse(text='{"scores": [{"id": "K1", "main_problems": "less vague", "validity": 6, "specificity": 6, "coverage": 6, "overall": 56}]}', finish_reason="stop")
        if role == "proposer":
            mod = {"source": "review", "operation": "add", "targets": [], "reason": "r", "expected_effect": "e",
                   "new_criteria": [{"question": "q1", "name": f"Point {k % 997}", "assertion": f"Explains point number {k % 997}", "weight": 3}]}
            return LLMResponse(text=json.dumps({"modifications": [mod]}), finish_reason="stop")
        return LLMResponse(text=f"Revised memo version {k % 9973}. " + "Holding and risk analysis. " * (k % 5 + 1), finish_reason="stop")
    return generate

def counting_uuid4():
    """Program ids are uuid4 and parent sampling sorts by id; numbered ids make a run reproducible."""
    import itertools, uuid
    counter = itertools.count(1)
    return lambda: uuid.UUID(int=next(counter))


def request_key(call):
    return json.dumps([call["role"], call["model"], call["system"], call["messages"], call["kw"]], sort_keys=True, ensure_ascii=False)
