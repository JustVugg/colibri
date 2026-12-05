#!/usr/bin/env python3
"""Generate an official Qwen4Moe oracle and fused F32 GGUF; never part of make check.

Requires requirements-qwen4-moe-tiny.txt and a llama.cpp checkout at the revision
below. The existing tiny shape/seed and serializer are shared; all model math
comes from Qwen4MoeForCausalLM, not Qwen4Exp or Colibri's tensor loader.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

LLAMA_REVISION = "4066b9d406ec1dd4f82809cd735f515adca607ce"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--llama-cpp', type=Path, required=True)
    a = ap.parse_args()
    llama = a.llama_cpp.resolve()
    revision = subprocess.check_output(['git', '-C', str(llama), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != LLAMA_REVISION:
        ap.error(f'llama.cpp must be at {LLAMA_REVISION}, got {revision}')
    sys.path[:0] = [str(llama / 'gguf-py'), str(llama)]
    import torch
    import transformers
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from make_qwen38_tiny import build, _reference
    import gguf
    from conversion.qwen4exp import Qwen4ExpTextModel
    torch.set_num_threads(2)
    out = a.out.resolve()
    build(out, model_classes=(transformers, Qwen4MoeForCausalLM, Qwen4MoeTextConfig))
    model = Qwen4MoeForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    prompt = [1, 3, 4, 5, 6]
    ref = _reference(model, prompt, 8)
    ref.update(schema_version=2, model='qwen4_moe_tiny', transformers_version=transformers.__version__,
               reference_dtype='float32', llama_cpp_revision=revision)
    captured = {}
    handles = []
    def save(name):
        def hook(module, inputs, output):
            t = output[0] if isinstance(output, tuple) else output
            captured[name] = t.detach().float().reshape(-1).tolist()
        return hook
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(save(f'layer_{i}')))
        handles.append(layer.attn_hyper_connection.register_forward_hook(save(f'mix_{i}')))
    with torch.no_grad():
        result = model(torch.tensor([prompt]), use_cache=False)
    for h in handles:
        h.remove()
    captured['logits'] = result.logits.float().reshape(-1).tolist()
    ref['prefill_values'] = captured
    (out / 'ref.json').write_text(json.dumps(ref, indent=2) + '\n')

    class TinyConverter(Qwen4ExpTextModel):
        model_arch = Qwen4ExpTextModel.model_arch
        no_mtp = True
        def set_vocab(self):
            # Numeric-ID oracle; tokenizer behavior is outside this fixture.
            self.gguf_writer.add_tokenizer_model('gpt2')
            self.gguf_writer.add_tokenizer_pre('gpt-2')
            self.gguf_writer.add_token_list([f't{i}' for i in range(64)])
            self.gguf_writer.add_token_types([1] * 64)
            self.gguf_writer.add_token_merges([])
            self.gguf_writer.add_eos_token_id(2)
    gg = out / 'fused.gguf'
    # llama.cpp otherwise derives general.name from the output directory.
    converter = TinyConverter(out, gguf.LlamaFileType.ALL_F32, gg, eager=True, model_name="Qwen4")
    converter.write()
    names = {t.name for t in gguf.GGUFReader(gg).tensors}
    for layer in range(4):
        suffixes = ['hc_attn_down_inject', 'hc_ffn_down_inject']
        if layer in (0, 2):
            suffixes += ['attn_qkv_gate', 'ssm_beta_alpha']
        for suffix in suffixes:
            name = f'blk.{layer}.{suffix}.weight'
            if name not in names:
                raise ValueError(f'converter omitted {name}')
    linked = out / 'gguf-link'
    linked.mkdir(exist_ok=True)
    (linked / 'config.json').write_bytes((out / 'config.json').read_bytes())
    (linked / 'gguf.json').write_text(json.dumps(dict(format='colibri-gguf-v1', gguf='../fused.gguf',
                                                    mode='link', arch='qwen4exp', parts=1)))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (out / 'model.safetensors', out / 'config.json', gg, out / 'ref.json')}
    (out / 'provenance.json').write_text(json.dumps(dict(transformers=transformers.__version__,
        torch=torch.__version__, llama_cpp=revision, sha256=hashes), indent=2) + '\n')


if __name__ == '__main__':
    main()
