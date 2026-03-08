"""
Simple logit attribution: which layers/heads contribute most to the top predicted token?
Uses TransformerLens: decompose_resid + logit_attrs (direct logit attribution).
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

    # Top predicted token at last position (we need the string for logit_attrs)
    last_logits = logits[0, -1, :]
    top_token_id = last_logits.argmax().item()
    answer_token = model.to_string(top_token_id)
    print(f"Top predicted next token: {answer_token!r}")

    # Decompose residual stream by layer (attention + MLP outputs)
    residual_stream, labels = cache.decompose_resid(return_labels=True, mode="full")
    # logit_attrs: contribution of each component to the logit of `answer_token`
    logit_attrs = cache.logit_attrs(residual_stream, answer_token)
    # Squeeze batch/pos dims for readability
    attrs = logit_attrs.squeeze()
    if attrs.dim() == 1:
        pass
    else:
        attrs = attrs[0, -1]  # last position
    attrs = attrs.tolist()

    print("\nDirect logit attribution (top 10 components for this token):")
    ranked = sorted(zip(labels, attrs), key=lambda x: -abs(x[1]))
    for label, val in ranked[:10]:
        print(f"  {label}: {val:.4f}")

    most_important = max(zip(labels, attrs), key=lambda x: abs(x[1]))
    print(f"\nMost important component: {most_important[0]} (attribution {most_important[1]:.4f})")
    print("Done.")

if __name__ == "__main__":
    main()
