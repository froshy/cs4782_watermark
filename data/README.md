# Data

This directory documents the external data dependencies used by the project.
Most runs do not require committed files inside `data/`; the notebooks fetch the dataset and models directly from Hugging Face.

## External dependencies

- Dataset: `allenai/c4`, config `realnewslike`
- Main model: `facebook/opt-1.3b`
- Oracle/perplexity model: `facebook/opt-2.7b`

## Where they are used

- `code/notebooks/figure2create_generations.ipynb`
  - loads `facebook/opt-1.3b`
  - streams `allenai/c4` / `realnewslike`
- `code/notebooks/Figure3generations.ipynb`
  - loads `facebook/opt-1.3b`
  - streams `allenai/c4` / `realnewslike`
- `code/notebooks/figure2PPLzscore.ipynb`
  - loads `facebook/opt-1.3b`
  - loads `facebook/opt-2.7b`
- `code/notebooks/figure3plots.ipynb`
  - loads `facebook/opt-1.3b` in an example cell
- `code/notebooks/fig4.ipynb`
  - loads `facebook/opt-1.3b`
  - loads `facebook/opt-2.7b`
  - streams `allenai/c4` / `realnewslike`

## Why the project can run without committed data files

The notebooks do not rely on a checked-in copy of the dataset or model weights. Instead, they are downloaded at runtime:

- the RealNewsLike evaluation text is loaded with `load_dataset(..., streaming=True)`
- the OPT models are loaded by Hugging Face model ID via `from_pretrained(...)`

## Optional local cache

Some notebooks point Hugging Face caching at `data/hf_cache/`, for example:

- `figure2create_generations.ipynb`
- `Figure3generations.ipynb`
- `fig4.ipynb`

This cache is an optional local state and is not committed.

## What belongs in this folder

Use `data/` for:

- this README
- instructions for obtaining external datasets/models
- optional small reproducibility artifacts such as fixed sample indices or prompt lists
- optional local caches such as `hf_cache/` if you want them outside the default Hugging Face cache location
