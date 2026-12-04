import matplotlib.pyplot as plt
import torch
import math
import os


def plot_attention( encoder, tokenizer, text, device, k=6, save_path="outputs/dpr/attention_maps"):

    # Plots attention map from encoder for a given text input
    # Parameters explained below
    # encoder : a TRAINED encoder (make sure that there are the correct weight files in retrieval_data)
    # tokenizer : the same tokenizer used to train encoder (ie; bert-base-uncased) for query
    # text : The text input to visualize attention for
    # device : cpu , cuda, or mps. 
    # k : number of heads to visualize
    # save_path : what it sounds like (path to save map to)

    encoder.eval()
    # tokenize text
    tok = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        #run query through encoder to get weights
        encoder(tok["input_ids"], tok["attention_mask"])

    #retrieve results
    tokens = tokenizer.convert_ids_to_tokens(tok["input_ids"][0][1:-1]) # Every time there is [1:-1] in this file it is so that the values [CLS] and [SEP] are not included in the mapping
    attns = [layer.last_attn[0].cpu() for layer in encoder.model]  
    pairs = top_maps(attns, k)

    #plot attention maps
    # Five per row is k>4
    n_cols = min(k, 5) if k > 4 else k
    n_rows = math.ceil(k / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows), squeeze=False)
    
    for i, (l, h) in enumerate(pairs):
        ax = axes[i // n_cols][i % n_cols]     
        #important detail here: vmax=0.5 is so that the brightest part of attention map goes to tokens with attention weight >=0.5 (half or more of the row tokens attention went to that token column)
        im = ax.imshow(attns[l][h][1:-1, 1:-1], cmap="viridis", vmin=0, vmax=0.5)
        ax.set_xticks(range(len(tokens)), tokens, rotation=90, fontsize=7)
        ax.set_yticks(range(len(tokens)), tokens, fontsize=7)
        ax.set_title(f"#{i+1}: layer {l}, head {h}", fontsize=9)

    for j in range(len(pairs), n_rows * n_cols):   # blank out leftover panels
        axes[j // n_cols][j % n_cols].axis("off")

    fig.suptitle(f'Query encoder attention: "{text}"')
    fig.tight_layout()

    os.makedirs(save_path, exist_ok=True)
    fig.savefig(os.path.join(save_path, f"attention_top{k}.png"), dpi=200)

    plt.close(fig)
    return pairs

def top_maps(attns, k):
    # When plotting a query attention map we only want the most relevant or "interesting" for the sake of conciseness (and space)
    # This functions takes in the attention weights and returns the top k most relevant heads (most visual heads)

    scored = []

    for l in range(len(attns)):
        for h in range(attns[l].shape[0]):
            # drop the [CLS] and [SEP] columns
            a = attns[l][h][1:-1, 1:-1]
            # get score of head (mean of each column, then max of the means)
            score = a.mean(dim=0).max().item()
            scored.append((score,l, h))
    #max first
    scored.sort(reverse=True)
    return [(l, h) for _, l, h in scored[:k]]