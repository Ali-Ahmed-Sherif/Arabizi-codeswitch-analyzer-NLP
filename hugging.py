# from huggingface_hub import login
# login() 

  # paste the new token into the box, not into the code
from datasets import load_dataset
ds = load_dataset("UBC-NLP/nilechat-arabizi-egy")
print(ds)
print(ds["train"][0])