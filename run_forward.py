"""
Run GPT-2 Small with TransformerLens: load model, forward pass with cache, print top logits.
"""
import torch
import transformer_lens

def main():
    print("Loading GPT-2 Small...")
    model = transformer_lens.HookedTransformer.from_pretrained("gpt2-small")
    model.eval()

    prompt = "The customer said the bank denied the loan because"
    print(f"\nPrompt: {prompt!r}")

    with torch.no_grad():
        logits, cache = model.run_with_cache(prompt)

    # logits: (batch, seq, vocab_size); we care about last token
    last_logits = logits[0, -1, :]
    probs = torch.softmax(last_logits, dim=-1)
    topk = torch.topk(probs, 10)

    print("\nTop 10 next-token predictions (last position):")
    for i, (idx, p) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), 1):
        tok = model.to_string(idx)
        print(f"  {i}. {tok!r}  {p:.4f}")

    print(f"\nCache keys (first 15): {list(cache.cache_dict.keys())[:15]}")
    print("Done.")

if __name__ == "__main__":
    main()
