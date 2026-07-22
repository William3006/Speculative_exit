import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from math import log2

def entropy(probs):
    shannon_ent_ind = [p*log2(p) for p in probs]
    return (-1*sum(shannon_ent_ind))

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.float16, device_map="auto", max_memory={0: "7GiB", "cpu": "16GiB"})

model.eval()

prompt = "The proof of the Riemann hypothesis relies on"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)
print(len(outputs.hidden_states))
print(outputs.hidden_states[0].shape)


W = model.model.embed_tokens.weight.to("cpu")


for i, hs in enumerate(outputs.hidden_states[1:], start=1):
    last_token = hs[0, -1, :].to("cpu")
    logits = (last_token @ W.T).float()
    probs = torch.softmax(logits, dim=-1)
    print(f"Layer {i}: {entropy(probs.tolist()):.4f}")
    