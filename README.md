# Turkish Transformer Language Model

A lightweight **decoder-only Transformer** implementation written in **PyTorch** for Turkish next-token prediction and text generation.

## Features

* Decoder-only Transformer architecture
* Turkish tokenizer support
* Training pipeline with PyTorch
* Automatic model saving/loading
* Temperature + Top-K text generation
* GPU (CUDA) support

---

## Project Structure

```text
.
├── main.py              # Train the model
├── test.py              # Load trained model and generate text
├── transformer.py       # Transformer model
├── train.py             # Training loop
├── generate.py          # Text generation
├── save_model.py        # Save model
├── load_model.py        # Load model
├── data_loader.py       # Dataset loader
├── turkish_tokenizer.py # Tokenizer
├── data.txt             # Training corpus
└── my_transformer.pt    # Saved model
```

---

## Model Configuration

Default configuration:

| Parameter           |            Value |
| ------------------- | ---------------: |
| Vocabulary Size     |            32768 |
| Context Length      |               24 |
| Embedding Dimension |             1024 |
| Attention Heads     |                2 |
| Batch Size          |               32 |
| Optimizer           |            AdamW |
| Loss Function       | CrossEntropyLoss |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/mfaruks/BasicTransformer.git
cd BasicTransformer
```

Create a virtual environment (optional):

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install torch
```

Install any additional dependencies required by your tokenizer implementation.

---

## Training

Place your training corpus inside:

```text
data.txt
```

Start training:

```bash
python main.py
```

After training finishes, the model is automatically saved as:

```text
my_transformer.pt
```

---

## Text Generation

Run:

```bash
python test.py
```

Change the prompt inside `test.py`:

```python
prompt = "Sabahattin Ali"
```

or any text you want.

---

## Architecture

The model consists of:

* Token Embedding
* Positional Embedding
* Decoder Block
* Language Modeling Head (Linear)

It predicts the **next token** for every position in the input sequence.

---

## Example

Input:

```text
Milliyetçinin
```

Output:

```text
Milliyetçinin ...
```

(The output depends on the trained model.)

---

## Future Improvements

* Multiple decoder blocks
* Multi-layer architecture
* Rotary Positional Embeddings (RoPE)
* Flash Attention
* Mixed Precision Training
* Beam Search
* Top-p (Nucleus) Sampling
* Checkpoint saving
* TensorBoard support

---
