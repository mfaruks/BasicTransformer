import torch
from turkish_tokenizer import TurkishTokenizer
from torch import nn
import torch.optim as optim

from data_loader import Loader
from transformer import Transformer
from train import Trainer
from save_model import save_model 
from generate import generate_text

BATCH_SIZE = 32
CONTEXT_LENGTH = 24
EMBEDDING_DIM = 1024
NUM_HEADS = 2

DATA_FILE_PATH = "data.txt"

tokenizer = TurkishTokenizer()
VOCAB_SIZE = 32768
UNK_TOKEN_ID = 1
PAD_TOKEN_ID = 5
EOS_TOKEN_ID = 6


with open(DATA_FILE_PATH, "r", encoding="utf-8") as file:
  content = file.read()
  tokens = tokenizer.encode(content)

loader = Loader(BATCH_SIZE, CONTEXT_LENGTH)
data_loader = loader.load(tokens)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Transformer(VOCAB_SIZE, EMBEDDING_DIM, NUM_HEADS, CONTEXT_LENGTH).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
EPOCHS = 20

trainer = Trainer(model=model, optimizer=optimizer, criterion=criterion, epochs=EPOCHS, tolerance=0.75)
model = trainer.train(data_loader, VOCAB_SIZE)

MODEL_PATH = "my_transformer.pt"
save_model(model, MODEL_PATH)

prompt = "Sabahattin Ali"

output = generate_text(model, tokenizer, prompt, device, CONTEXT_LENGTH)

print(f"prompt:\n{prompt}")
print(f"\noutput:\n{output}")
