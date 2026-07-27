import torch

class Trainer():
    def __init__(self, model=None, optimizer=None, criterion=None, epochs=20, tolerance=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion =criterion
        self.epochs = epochs
        self.tolerance = tolerance
    
    def train(self, data_loader, vocab_size):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Model training step: {device} is using now")
        
        self.model.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0

            for x_batch, y_batch in data_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                y_batch = y_batch.transpose(0, 1)

                self.optimizer.zero_grad()

                logits = self.model(x_batch)

                loss = self.criterion(logits.view(-1, vocab_size), y_batch.reshape(-1))

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(data_loader)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{self.epochs}] - Avg. loss: {avg_loss:.4f}")

            if self.tolerance is not None and avg_loss <= self.tolerance:
                print(f"Avg. loss {avg_loss:.4f} <= tolerance {self.tolerance}, stopping early at epoch {epoch+1}.")
                break
        
        return self.model
