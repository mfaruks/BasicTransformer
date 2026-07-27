import torch
from transformer import Transformer


def load_model(device=None, path=None, 
               vocab_size=None, embedding_dim=None, 
               num_heads=None, context_length=None):
    model = Transformer(vocab_size, embedding_dim, num_heads, context_length)     
    model.load_state_dict(torch.load(path, map_location=device))
    print("Model loaded succesfully.")
    return model.to(device)
