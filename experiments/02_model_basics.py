import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype = torch.float16, device_map = "auto", max_memory={0: "7GiB", "cpu": "16GiB"})
#print(model.config.num_hidden_layers) //28Layers
#print(model.config.hidden_size) //3584 size of hidden state vector 
#print(model.config.vocab_size) //152064 vocan layer

print(model.config.num_hidden_layers)
print(model.config.hidden_size)
print(model.config.vocab_size)
print(model.hf_device_map)

tokens = tokenizer("The capital of France is", return_tensors="pt")
print(tokens["input_ids"])
print(tokens["input_ids"].shape)