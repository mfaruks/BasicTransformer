from torch import nn
from decoder import Decoder
from embedder import Embedding

"""
Usage;
    model = Transformer(25000, 1024, 3, 48)
    logits = model(batch_1)
    "returns logits of inputs, ready for next block input or softmax to next token prediction"
"""

class Transformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, context_length):
        super().__init__()

        self.embedding = Embedding(vocab_size, embedding_dim, context_length)

        self.decoder_block = Decoder(embedding_dim, num_heads, context_length)

        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):

        x = self.embedding(x)

        x = self.decoder_block(x)

        logits = self.lm_head(x)

        return logits
