# nanoGPT From Scratch

This project is a beginner-friendly rebuild of the core idea behind nanoGPT:

```text
text -> tokens -> batches -> Transformer -> loss -> training -> generated text
```

It trains a tiny character-level GPT-style language model on the Tiny Shakespeare dataset.

[Open the notebook in Colab](https://colab.research.google.com/github/GarryCodespace/NanoGPT-/blob/main/nanoGPT.ipynb)

## What This Project Teaches

- How raw text becomes token IDs.
- How language-model training pairs are created.
- Why the target is the input shifted by one character.
- How causal self-attention works.
- Why masking prevents the model from seeing future tokens.
- How multi-head attention combines several attention heads.
- What positional encoding adds.
- How Transformer blocks use residual connections and layer normalization.
- How cross-entropy loss trains next-token prediction.
- How a trained model generates text one token at a time.

## Project Flow

```text
1. Download Tiny Shakespeare
2. Build character vocabulary
3. Encode text into integers
4. Split train / validation data
5. Create random training batches
6. Build one self-attention head
7. Build multi-head attention
8. Add feedforward network
9. Add Transformer blocks
10. Train a tiny GPT model
11. Plot train / validation loss
12. Generate text from a prompt
```

## Main Notebook

```text
nanoGPT.ipynb
```

The notebook is meant to be read from top to bottom. It starts with simple tokenization and gradually builds toward a complete GPT-style model.

## How To Run

### Option 1: Run In Google Colab

Open:

[nanoGPT.ipynb in Colab](https://colab.research.google.com/github/GarryCodespace/NanoGPT-/blob/main/nanoGPT.ipynb)

Then run:

```text
Runtime -> Run all
```

For faster training:

```text
Runtime -> Change runtime type -> T4 GPU
```

### Option 2: Run Locally

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then open:

```text
nanoGPT.ipynb
```

Run the cells from top to bottom.

## Default Model Size

The notebook uses a small model by default:

```python
embed_dim = 128
num_heads = 4
num_layers = 2
block_size = 64
batch_size = 16
num_iterations = 500
```

This is intentional. It makes the project easier to run on Colab, CPU, GPU, or Apple Silicon.

The goal is to reproduce the core idea, not train a production-scale GPT.

## Important Detail: Loss

At the start of training, a random character model should have loss near:

```text
log(vocab_size)
```

Tiny Shakespeare has about 65 unique characters, so random-start loss is roughly:

```text
log(65) = 4.17
```

If the first printed loss looks extremely tiny, such as `0.02`, the logging calculation is wrong. This notebook fixes that by averaging only over the losses that actually exist.

## What Generated Text Means

The model is not a chatbot. It is a base language model.

It learns:

```text
given previous characters, predict the next character
```

Generation works by repeating:

```text
predict next token -> append it -> predict next token -> append it
```

After short training, the output may look messy. After longer training, it starts to learn Shakespeare-like structure, names, spacing, and words.

## Relationship To Karpathy nanoGPT

This is inspired by Andrej Karpathy's nanoGPT and the "makemore / nanoGPT" learning style, but this repo is written as a beginner learning notebook.

The real nanoGPT repo is more production-style:

- config files
- checkpoints
- training scripts
- sampling scripts
- more optimized code

This notebook is more educational:

- one concept at a time
- visible tensor shapes
- small model defaults
- explanations beside the code

## Next Improvements

- Add checkpoint saving and loading.
- Add top-k sampling.
- Add a prompt input cell.
- Add a comparison between small and larger model settings.
- Train longer on GPU and include sample outputs.

