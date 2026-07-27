from torch.utils.data import TensorDataset, DataLoader
import torch

"""
    Usage;
    loader = Loader(tokens, 32, 48)
    data_loader = loader.load()
    "ready to iterate batches"
"""

class Loader():
    def __init__(self, batch_size, context_length):
        self.batch_size = batch_size
        self.context_length = context_length
        
    def load(self, tokens):
        inputs = []
        outputs = []
        for token_idx in range(len(tokens)):
            if abs(token_idx - len(tokens)) == self.context_length:
                break
            input = []
            output = []
            for i in range(self.context_length):
                input.append(tokens[token_idx+i])
                output.append(tokens[token_idx+i+1])
            inputs.append(input)
            outputs.append(output)

        X = torch.tensor(inputs)
        y = torch.tensor(outputs)

        dataset = TensorDataset(X, y)

        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
