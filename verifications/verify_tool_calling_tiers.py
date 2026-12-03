
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lollms_client.lollms_llm_binding import LollmsLLMBinding
from lollms_client.llm_bindings._tool_capability import (
    resolve_native_tool_support,
    model_is_known_non_native,
)
from lollms_client.lollms_discussion._mixin_chat import _binding_supports_native_tools


class _StubBase(LollmsLLMBinding):
    BindingName = "_StubBase"
    def __init__(self, model_name=None, **kw):
        self.model_name = model_name
        self.supports_native_tools = kw.get("supports_native_tools", False)
    def generate_text(self, *a, **k): return ""
    def tokenize(self, t): return []
    def detokenize(self, t): return ""
    def count_tokens(self, t): return 0
    def embed(self, t, **k): return []
    def get_model_info(self): return {}
    def load_model(self, n): return True
    def list_models(self): return []


def _no_native(model_name=None, **kw):
    b = _StubBase(model_name=model_name)
    return b


def _overrides_gfm(model_name=None, **kw):
    b = _StubBase(model_name=model_name)
    def gfm(*a, **k): return ""
    b.generate_from_messages = gfm
    return b


def _explicit_flag(model_name=None, **kw):
    b = _StubBase(model_name=model_name)
    b.supports_native_tools = True
    return b


def _seam_override_true(model_name=None, **kw):
    b = _StubBase(model_name=model_name)
    b.model_supports_native_tools = lambda m=None: True
    return b


CASES = [
    (_no_native, "gpt-4o", False, "no-native binding"),
    (_overrides_gfm, "gpt-4o", True, "override gfm, capable model"),
    (_overrides_gfm, "gpt-3.5-turbo-instruct", False, "override gfm, instruct"),
    (_overrides_gfm, "Qwen/Qwen2.5-7B-Instruct", True, "override gfm, Qwen chat"),
    (_overrides_gfm, "tinyllama:latest", False, "override gfm, tinyllama"),
    (_explicit_flag, "gpt-4o", True, "explicit flag, capable"),
    (_explicit_flag, "text-davinci-003", False, "explicit flag, legacy"),
    (_seam_override_true, "gpt-3.5-turbo-instruct", True, "seam override wins"),
]

print("=" * 78)
print("FULL TIER MATRIX (resolver + mixin probe)")
print("=" * 78)
fails = 0
for factory, model, expected, label in CASES:
    binding = factory(model_name=model)
    got_resolver = resolve_native_tool_support(binding, model)
    got_mixin = _binding_supports_native_tools(binding)
    ok = (got_resolver == expected) and (got_mixin == expected)
    if not ok:
        fails += 1
    print(
        f"{'PASS' if ok else 'FAIL'} | {label:<32} model={str(model):<26} "
        f"resolver={got_resolver} mixin={got_mixin} expected={expected}"
    )

print("-" * 78)
print(f"{'ALL PASS' if fails == 0 else str(fails) + ' FAILURE(S)'}")
