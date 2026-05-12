# CS4782: A Watermark for Large Language Models Reimplementation

## Introduction

This repository contains our CS4782 final project re-implementation of [_A Watermark for Large Language Models_ (Kirchenbauer et al.)](https://arxiv.org/abs/2301.10226), a project focused on reproducing key empirical results from the paper. The paper's main contribution is a lightweight token-level watermarking method that biases generation toward a pseudo-random "green list" and later detects watermark presence with a statistical z-score test.

## Chosen Result

We aimed to reproduce the paper's Figure 2 and Figure 3 style results, and we also built a Figure 4-style ROC evaluation to study watermark detectability versus text quality under our implementation. These results matter because they show the central tradeoff in the paper: stronger watermark signals improve detectability, but can affect fluency and perplexity depending on decoding strategy and hyperparameters.

Original-paper targets:

- Figure 2: tradeoff between average z-score and perplexity for generated text of length about 200 tokens
- Figure 3: average z-score as a function of generated length `T` under multinomial sampling and beam search
- Figure 4: ROC-style evaluation of watermark detectability across watermark strengths and decoding strategies

## GitHub Contents

- `code/`: reimplementation modules plus notebooks for generation, scoring, and plotting
- `data/`: dataset/model dependency notes and local data instructions
- `results/`: saved figures and experiment outputs
- `poster/` and `report/`: final course deliverables

## Re-implementation Details

Our implementation uses `facebook/opt-1.3b` as the generation model, `facebook/opt-2.7b` as an oracle model for perplexity, and the `allenai/c4` `realnewslike` split as the evaluation source. We stream the validation split rather than storing a fixed local dataset copy, so experiments operate on the first valid streamed samples encountered under our filtering logic. We re-implemented the soft watermark processor, detector, prompt processing, and perplexity pipeline ourselves, then evaluated watermark behavior with z-scores, perplexity, and ROC-style comparisons across `gamma`, `delta`, and decoding settings.

We did not fully reproduce every detail of the original paper's setup, and several notebook experiments are simplified for tractability. In particular, our multinomial sampling runs used `temperature=1.0` rather than the paper's `0.7`, and our Figure 4 experiment does not include the `delta=10` result. The Figure 4 ROC pipeline is also capped at 500 saved samples per condition and writes line-buffered JSONL outputs so runs can be resumed. The main practical differences are our model choices, our notebook-first workflow, and our use of saved intermediate results for plotting and reruns.

## Reproduction Steps

1. Create and activate a Python or Conda environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Use the notebooks in `code/notebooks/` to regenerate results:
   - `figure2create_generations.ipynb`
   - `figure2PPLzscore.ipynb`
   - `Figure3generations.ipynb`
   - `figure3plots.ipynb`
   - `fig4.ipynb`

The notebooks expect Hugging Face model downloads and access to the streamed RealNewsLike dataset; see [data/README.md](data/README.md). A CUDA-capable GPU is strongly recommended for full reproduction, especially for OPT-1.3B generation and OPT-2.7B perplexity scoring.

## Results / Insights

Our reimplementation reproduces the paper's main qualitative findings: lightweight watermarking is feasible, increasing watermark strength generally improves detectability, and beam search tends to produce larger z-scores than multinomial sampling at similar quality levels. Someone using this repo should expect to recover similar trends to the original paper in the tradeoff between z-score, perplexity, and ROC behavior, even though exact values differ because of implementation and experimental changes. The saved outputs in `results/` include our recreated tradeoff plots, z-score-versus-length curves, and ROC figures.

Example result artifacts:

![Figure 2 Beam Search](results/figure2_beam.png)
![Figure 3 Gamma Sweep](results/multi_delta5_z_vs_t.png)
![Figure 4 ROC](results/fig4.png)

## Conclusion

This reimplementation supports the paper's core claim that lightweight watermarking can be made statistically detectable while preserving useful text quality, but it is also quite sensitive to decoding strategy, temperature, model choice, and watermark parameters. Overall, we were able to reproduce results that are qualitatively similar to those reported in the original paper, while also seeing how small implementation differences can shift the final metrics.

## References

1. Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). A watermark for large language models. _Proceedings of the 40th International Conference on Machine Learning_, _202_, 17061–17084. PMLR.
2. Zhang, S., Roller, S., Goyal, N., Artetxe, M., Chen, M., Chen, S., Dewan, C., Diab, M., Li, X., Lin, X. V., Mihaylov, T., Ott, M., Shleifer, S., Shuster, K., Simig, D., Singh Koura, P., Sridhar, A., Wang, T., & Zettlemoyer, L. (2022). _OPT: Open pre-trained transformer language models_. arXiv. https://arxiv.org/abs/2205.01068
3. Allen Institute for AI. (2021). _allenai/c4/realnewslike_ [Dataset]. Hugging Face. https://huggingface.co/datasets/allenai/c4/tree/main/realnewslike

## Acknowledgements

This project was completed as part of CS4782 coursework, which helped shape the experimental scope, deliverables, and evaluation standards. We also benefited from the open-source tooling ecosystem around PyTorch, Hugging Face, and the public release of the original paper and its ideas.
