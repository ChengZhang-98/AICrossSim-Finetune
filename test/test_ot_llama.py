import torch
from mase_triton.utils.torch_module import get_layer_name

from new_compute.optical.ot_llama import transform_llama

attn_config = dict(
    q_levels=256,
    q_lut_min=0.020040,
    q_quantiles=None,
    q_smooth_factor=0.9,
    q_init_seed=0,
    q_bypass=False,
)

fc_config = dict(
    q_levels=256,
    q_lut_min=0.020040,
    q_quantiles=None,
    q_smooth_factor=0.9,
    q_init_seed=0,
    q_bypass=False,
)

lora_fc_config = fc_config | dict(r=32, lora_alpha=32)


def test_transform_llama():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "AICrossSim/clm-60m"

    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def forward_hook(module, input, output):
        layer_name = get_layer_name(model, module)
        try:
            input_tensor = input[0]
            layer_name = get_layer_name(model, module)
            if not torch.isfinite(input_tensor).all():
                print(f"Non-finite input detected in {layer_name}")
                raise RuntimeError(f"Non-finite tensor detected in {layer_name}")
            output_tensor = output
            if not torch.isfinite(output_tensor).all():
                print(f"Non-finite output detected in {layer_name}")
                raise RuntimeError(f"Non-finite tensor detected in {layer_name}")
        except Exception as e:
            print(f"Error in forward hook of {layer_name}: {e}")
            raise e

    tokenizer.pad_token = tokenizer.eos_token
    text = "Hello, my dog is cute"
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    model.cuda()
    hook_handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hook_handles.append(module.register_forward_hook(forward_hook))
    with torch.no_grad():
        original_outputs = model(**inputs)
        original_logits = original_outputs.logits
    for handle in hook_handles:
        handle.remove()
    model.cpu()
    replaced_layers = transform_llama(model, attn_config, fc_config, use_lora=False)
    # print(f"Replaced layers: {replaced_layers}")
    print(f"Total replaced layers: {len(replaced_layers)}")
    model.cuda()
    # register forward hooks to check for non-finite tensors
    hook_handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hook_handles.append(module.register_forward_hook(forward_hook))
    with torch.no_grad():
        ot_outputs = model(**inputs)
        ot_logits = ot_outputs.logits
    for handle in hook_handles:
        handle.remove()
    error_ratio = torch.norm(original_logits - ot_logits) / torch.norm(original_logits)
    print(f"Error ratio: {error_ratio}")


if __name__ == "__main__":
    test_transform_llama()
