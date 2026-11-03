"""Offline checks against the installed CLH environment; no model requests."""
import re
from qwen_clh_adapter import init_client_fn, ANALYZE_REGEX, IDS_REGEX
from agents.analyse_agent import BaseAnalyseAgent
from agents.locate_agent import LocateAgent
from agents.verify_agent import VerifyAgent
from agents.assign_agent import AssignAgent


def main():
    client = init_client_fn(provider="vllm", deployment="qwen38-27b",
                            api_base="http://127.0.0.1:6538/v1",
                            endpoint="chat/completions", use_cache=False)()
    for regex in (ANALYZE_REGEX, IDS_REGEX):
        request = client.validate_request({"messages": [{"role":"user", "content":"synthetic"}],
                                           "max_tokens":5000, "temperature":0,
                                           "structured_outputs":{"regex":regex}})
        assert request["structured_outputs"] == {"regex":regex}
        assert request["chat_template_kwargs"] == {"enable_thinking":False}
        assert request["max_tokens"] == 5000
    analyse = object.__new__(BaseAnalyseAgent)
    for answer, expected in (("<answer>alpha\nbeta</answer>", ["alpha", "beta"]),
                              ("<answer>NONE</answer>", [])):
        assert re.fullmatch(ANALYZE_REGEX, answer)
        assert analyse.parser(answer)["output"] == expected
    for cls in (LocateAgent, VerifyAgent, AssignAgent):
        agent = object.__new__(cls)
        for answer, expected in (("<answer>0</answer>", [0]), ("<answer>1,2</answer>", [1,2])):
            assert re.fullmatch(IDS_REGEX, answer)
            assert agent.parser(answer)["output"] == expected
    for malformed in ("alpha\nbeta", "<answer></answer>", "<answer> \n </answer>",
                      "<think>text</think><answer>alpha</answer>", "<answer>alpha"):
        assert not re.fullmatch(ANALYZE_REGEX, malformed)
    print("PASS: field serialization, thinking disabled, all four parsers, empty sentinel, format rejection")


if __name__ == "__main__":
    main()
