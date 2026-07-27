from torch import nn
import torch

"""
Usage;
    embeddings = BenimEmbedding(25000, 1024, 48)
    return embeddings(batch_1) as position_embeddings plus token_embeddings
    'Tokens turn into embeddings vectors'
"""

class Embedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, context_length):
        super().__init__()
        self.context_length = context_length

        self.tok_embedding = nn.Embedding(vocab_size, embedding_dim)

        self.pos_embedding = nn.Embedding(context_length, embedding_dim)

    def forward(self, x):
        batch_size, seq_len = x.shape

        word_embeddings = self.tok_embedding(x)

        pos_indices = torch.arange(0, seq_len, device=x.device)

        position_embeddings = self.pos_embedding(pos_indices)

        x_ready = word_embeddings + position_embeddings

        return x_ready.transpose(0, 1)
