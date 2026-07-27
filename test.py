from turkish_tokenizer import TurkishTokenizer
tokenizer = TurkishTokenizer()

import torch

from generate import generate_text
from load_model import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATH = "my_transformer.pt"
VOCAB_SIZE = 32768
EMBEDDING_DIM = 1024
NUM_HEADS = 2
CONTEXT_LENGTH = 24

model = load_model(device=device, path=PATH, 
                   vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM, 
                   num_heads=NUM_HEADS, context_length=CONTEXT_LENGTH)

print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"\nParametre sayısı: {total_params:,}")

prompt = "Milliyetçinin"

output = generate_text(model, tokenizer, prompt, device, CONTEXT_LENGTH)

print(f"\nprompt:\n{prompt}")
print(f"\noutput:\n{output}")
