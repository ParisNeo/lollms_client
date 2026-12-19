
"""
Binding commands & description.yaml — a runnable example.

Demonstrates the full lifecycle of discovering a binding's manifest and
executing its declared commands, without hard-coding any binding knowledge:

  1. Discover bindings of a modality and read a binding's description.yaml
     (no instantiation, zero side effects).
  2. Read the three declaration blocks: global_input_parameters,
     model_input_parameters, commands.
  3. Instantiate the binding with a global-input-parameter config.
  4. Show UI-ready command help via binding.get_command_help().
  5. Run a declared command (llama_cpp_server "binary_info": no parameters)
     and interpret its {status, message} return dict.
  6. Show how to run a parameterised command (pull_model) from a declared
     template, using a progress callback.
"""
from __future__ import annotations

from lollms_client.lollms_bindings_utils import list_bindings, get_binding_desc
from lollms_client.lollms_llm_binding import LollmsLLMBindingManager

MODALITY = "llm"
BINDING_NAME = "llama_cpp_server"


def main() -> None:
    # ── 1. Discover bindings and read the raw description.yaml ───────────────
    available = list_bindings(MODALITY)
    print(f"Available {MODALITY} bindings ({len(available)}): {', '.join(available[:6])} ...")

    desc = get_binding_desc(BINDING_NAME, MODALITY)
    if "error" in desc:
        print(f"[skip] {BINDING_NAME}: {desc['error']}")
        return

    # ── 2. The three declaration blocks ──────────────────────────────────────
    global_fields = desc.get("global_input_parameters", [])
    profile_fields = desc.get("model_input_parameters", [])
    commands = desc.get("commands", [])

    print(f"\n{BINDING_NAME} — {desc.get('title', '')}")
    print(f"  global_input_parameters : {len(global_fields)}")
    print(f"  model_input_parameters  : {len(profile_fields)}")
    print(f"  commands                : {len(commands)}")
    for cmd in commands:
        flags = []
        if cmd.get("templates"):
            flags.append(f"{len(cmd['templates'])} templates")
        if cmd.get("interactive"):
            flags.append("interactive")
        suffix = f"  ({', '.join(flags)})" if flags else ""
        print(f"    • {cmd['name']:<24} {cmd.get('title', '')}{suffix}")

    # ── 3. Build the instance config from the declared global fields ─────────
    # Start from declared defaults, then override what we care about.
    binding_config = {f["name"]: f.get("default") for f in global_fields}
    binding_config["host"] = "localhost"
    binding_config["port"] = 0  # auto-assign
    binding_config["models_path"] = "data/models/llama_cpp_models"
    binding_config["binaries_path"] = "data/bin/llama_cpp_bin"

    manager = LollmsLLMBindingManager()
    binding = manager.create_binding(BINDING_NAME, **binding_config)

    # ── 4. UI-ready command help from the instance ───────────────────────────
    # get_command_help() normalises the manifest into self-describing dicts and
    # flags `invocable` = whether the binding actually implements the method.
    print("\nCommand help (binding.get_command_help()):")
    for help_entry in binding.get_command_help()[:4]:
        invocable = "✅" if help_entry["invocable"] else "⚠️ (not implemented)"
        print(f"  - {help_entry['name']} {invocable} — {help_entry['title']}")
        for p in help_entry["parameters"]:
            req = "mandatory" if p["mandatory"] else f"default={p['default']!r}"
            print(f"      · {p['name']} ({p['type']}, {req})")

    # ── 5. Run a parameterless command and interpret the return dict ─════════
    # `binary_info` is declared in description.yaml with `parameters: []`
    # and returns {"status": bool, "message": str}.
    print("\nRunning command 'binary_info' ...")
    result = binding.binary_info()
    ok = bool(result.get("status"))
    print(f"  {'✅' if ok else '❌'} status={ok}")
    print(f"  message: {result.get('message', '')[:300]}")

    # ── 6. Run a parameterised command from a declared template ──────────────
    # `pull_model` declares templates with ready-made repo_id / filename.
    # A GUI would let the user pick one; here we read the first template and
    # drive a progress callback. (Commented out so the example never downloads
    # a multi-GB model by accident — uncomment to actually run it.)
    #
    # pull_cmd = next(c for c in commands if c["name"] == "pull_model")
    # tpl = pull_cmd["templates"][0]
    # print(f"\nDownloading via template: {tpl['name']}")
    # def on_progress(data: dict) -> None:
    #     msg = data.get("message", "")
    #     total = data.get("total") or 100
    #     pct = int((data.get("completed") or 0) / total * 100)
    #     print(f"  [{pct:>3}%] {msg}")
    # result = binding.pull_model(**tpl["parameters"], progress_callback=on_progress)
    # print(result)


if __name__ == "__main__":
    main()
