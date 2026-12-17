#!/usr/bin/env python3
"""Merge a LoRA adapter into the base weights and save a standalone model.

WHY THIS EXISTS. vLLM 0.19.1 accepts a `LoRARequest` for Qwen3.5 (`Qwen3_5ForConditionalGeneration`
declares SupportsLoRA) and then SILENTLY IGNORES IT -- no error, no warning. Measured 2026-09-11 on
the SFT'd 0.8B with greedy decoding, same prompt, same adapter:

    HF+PEFT    : 'okay'   'yeah'              'red'
    vLLM +lora : 'yup'    'yup we have cats'  "what color's this?"
    vLLM base  : 'yup'    'yup we have cats'  "what color's this?"     <- byte-identical to +lora

So an arm evaluated through vLLM's LoRA path is a re-run of the BASE model wearing the SFT label,
which is the worst kind of measurement error: it looks like "SFT barely helped". Merging removes the
serving path from the question -- the adapter becomes ordinary weights, and vLLM has nothing to skip.

Verify, don't trust: --verify regenerates a few slots greedily through HF+PEFT and through the merged
model and asserts the text matches, so a future vLLM/peft version change cannot reintroduce the bug
unnoticed.

  python scripts/train/merge_adapter.py --run data/train_runs/sft_qwen3.5-0.8b
  python scripts/train/merge_adapter.py --run ... --adapter-subdir adapter_step1000 --verify
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="sft.py output dir (holds adapter/ and sft_summary.json)")
    ap.add_argument("--adapter-subdir", default="adapter")
    ap.add_argument("--out", default=None, help="default: <run>/merged")
    ap.add_argument("--base", default=None, help="override base model id (default: from sft_summary.json)")
    ap.add_argument("--mm-shell", action=argparse.BooleanOptionalAction, default=True,
                    help="write the merged weights inside the base's MULTIMODAL config/shell "
                         "(default on; required for vLLM to load a Qwen3.5 merge)")
    ap.add_argument("--verify", action="store_true", help="greedy-decode a few slots through both paths")
    ap.add_argument("--verify-slots", type=int, default=3)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    run = Path(a.run)
    adapter = run / a.adapter_subdir
    out = Path(a.out or (run / "merged"))
    base_id = a.base
    if not base_id:
        summary = json.loads((run / "sft_summary.json").read_text())
        base_id = summary["model"]
    print(f"[merge] base={base_id} adapter={adapter} -> {out}")

    tok = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16)
    peft_model = PeftModel.from_pretrained(model, str(adapter))
    n_lora = sum(1 for n, _ in peft_model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        sys.exit(f"[merge] no LoRA modules found in {adapter} -- refusing to write a copy of the base")
    merged = peft_model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)

    if a.mm_shell:
        # Qwen3.5 ships as a MULTIMODAL checkpoint (Qwen3_5ForConditionalGeneration: a vision tower
        # plus `model.language_model.*`). We train the text model, so save_pretrained would write a
        # text-only config (Qwen3_5TextConfig) -- and vLLM's Qwen3.5 loader rejects exactly that:
        #   TypeError: Expected vllm...Qwen3_5Config, but found ...Qwen3_5TextConfig
        # So pour the merged text weights back into the original multimodal shell: keys map
        # model.X -> model.language_model.X (lm_head is shared), the vision tower is copied
        # untouched, and the config stays the one vLLM knows how to load.
        from transformers import AutoModelForImageTextToText
        shell = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16)
        shell_sd, text_sd = shell.state_dict(), merged.state_dict()
        moved = 0
        for k, v in text_sd.items():
            tgt = k if k.startswith("lm_head") else "model.language_model." + k[len("model."):]
            if tgt in shell_sd and shell_sd[tgt].shape == v.shape:
                shell_sd[tgt].copy_(v)
                moved += 1
        missing = len(text_sd) - moved
        if missing:
            sys.exit(f"[merge] {missing} text tensors did not map into the multimodal shell -- aborting")
        print(f"[merge] poured {moved} tensors into the multimodal shell "
              f"(+{len(shell_sd) - moved} vision/other kept)")
        shell.save_pretrained(str(out), safe_serialization=True)
    else:
        merged.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    if a.mm_shell:
        # A multimodal shell must ship its PROCESSOR too: vLLM builds the Qwen3.5 image processor
        # while loading and dies with "Can't load image processor ... containing a
        # preprocessor_config.json" otherwise. Saving the base's processor also carries
        # chat_template.jinja across, which is what keeps the served prompt byte-identical to the
        # one sft.py trained on.
        try:
            from transformers import AutoProcessor
            AutoProcessor.from_pretrained(base_id).save_pretrained(str(out))
        except Exception as e:  # noqa: BLE001 - fall back to copying the files we know are needed
            print(f"[merge] AutoProcessor save failed ({type(e).__name__}); copying config files")
            from huggingface_hub import hf_hub_download
            for extra in ("preprocessor_config.json", "video_preprocessor_config.json",
                          "chat_template.jinja"):
                try:
                    shutil.copy(hf_hub_download(base_id, extra), out / extra)
                except Exception:  # noqa: BLE001,PERF203 - not every repo ships every file
                    pass
    print(f"[merge] merged {n_lora} LoRA modules -> {out}  "
          f"({sum(f.stat().st_size for f in out.glob('*.safetensors')) / 2**30:.1f} GiB)")
    (out / "merge_info.json").write_text(json.dumps(
        {"base": base_id, "adapter": str(adapter), "lora_modules": n_lora}, indent=1))

    if a.verify:
        import generate
        from policy_hf import format_prompt
        slots = generate.load_replay_slots("data/seeds/replay_contexts_v2test.json", "eng", "5-6")[:a.verify_slots]
        prompts = [format_prompt(tok, generate.build_replay_system_prompt(
            "5-6", "eng", "baseline", s["context"], None), generate._replay_messages(s["context"], "eng"), False)
            for s in slots]

        def greedy(m):
            m = m.cuda().eval()
            outs = []
            for p in prompts:
                enc = tok(p, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o = m.generate(**enc, max_new_tokens=48, do_sample=False,
                                   eos_token_id=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
                outs.append(tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
            return outs

        a_txt = greedy(peft_model)
        del model, peft_model
        torch.cuda.empty_cache()
        if a.mm_shell:
            from transformers import AutoModelForImageTextToText
            reload = AutoModelForImageTextToText.from_pretrained(str(out), dtype=torch.bfloat16)
        else:
            reload = AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.bfloat16)
        b_txt = greedy(reload)
        ok = a_txt == b_txt
        for i, (x, y) in enumerate(zip(a_txt, b_txt)):
            print(f"  [{i}] peft {x[:60]!r}\n      merged {y[:60]!r}  {'OK' if x == y else 'MISMATCH'}")
        print(f"[merge] verify: {'PASS' if ok else 'FAIL'}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
