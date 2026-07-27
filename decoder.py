from torch import nn
import torch

"""
Usage;
    decoder = Decoder(1024, 3, 48)
    return decoder(batch_1)
    "return masked attention features of input tokens"
"""

class Decoder(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        self.attn = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads)

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        res = x  

        attn_out, _ = self.attn(x, x, x, attn_mask=self.causal_mask)

        x = self.norm1(attn_out + res)

        res = x 

        mlp_out = self.mlp(x)

        x = self.norm2(mlp_out + res)

        return x 
