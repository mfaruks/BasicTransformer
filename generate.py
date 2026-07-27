import torch

def generate_text(
    model,
    tokenizer,
    prompt,
    device,
    context_length,
    max_tokens=100,
    temperature=0.7,
    top_k=10,
):

    token_ids = tokenizer.encode(prompt)

    model.eval()

    with torch.no_grad():

        for _ in range(max_tokens):

            if len(token_ids) < context_length:
                current = token_ids + [0] * (context_length - len(token_ids))
                target_index = len(token_ids) - 1
            else:
                current = token_ids[-context_length:]
                target_index = -1

            x = torch.tensor([current], device=device)

            logits = model(x)
            logits = logits[target_index, 0]

            # Temperature
            logits = logits / temperature

            # Top-K
            top_scores, top_indices = torch.topk(logits, top_k)

            probs = torch.softmax(top_scores, dim=-1)

            sampled = torch.multinomial(probs, 1)

            next_token = top_indices[sampled].item()

            token_ids.append(next_token)

    return tokenizer.decode(token_ids)
