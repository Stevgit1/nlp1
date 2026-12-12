# Stanford natural language inference

- Introduce NLI: premise + hypothesis, three labels (entailment, neutral, contradiction)
- Introduce SNLI (Bowman et al., 2015): \~550k premise-hypothesis pairs, crowd-sourced captions
- Setup used across all experiments: 5-fold stratified cross-validation, accuracy + macro-F1, so all methods are compared on the same folds
- State the thesis up front: choosing the modern approach does not always improve performance; the method must match the task

# Relative frequencies

- The classical baseline: represent text by token counts, not meaning
- TF-IDF: downweight frequent tokens, keep distinctive ones (like "no", "not") as sharp features
- Separate premise and hypothesis blocks so roles stay distinct
- Logistic regression and a one-hidden-layer MLP on top
- Headline number: \~70.6% accuracy on fold 0 — surprisingly hard to beat

# Word embeddings

- The more modern idea: dense vectors where related words sit near each other (fastText, subword coverage &gt;99.9%)
- Why it should help NLI: "a dog is running" and "an animal is outside" share no content words, yet entailment is plausible
- Why it might not: distributional similarity is symmetric — hot/cold and standing/sitting also end up close, which is exactly the signal contradiction detection needs

## TF-IDF MLP beats mean-pooled fastText embeddings

- Embed-and-pool: average frozen fastText vectors per sentence (premise/hypothesis pooled separately, then concatenated)
- Result: 58.5% vs 70.6% for TF-IDF MLP, a 12-point loss for the "modern" method
- The explanation is the interesting part, not the number:
  - averaging dilutes decisive low-frequency words ("no") that TF-IDF keeps as distinct features
  - the same similarity property that helps paraphrase-style entailment actively hurts contradiction detection
- Lesson: the improvement was in theory, the dataset wanted something else; know your data before upgrading your representation

## GRU outperforms TF-IDF

- Same frozen fastText embeddings, but read in order by a single-layer GRU (hidden size 128); final states concatenated premise-first
- Result: 72.4% mean accuracy across 5 folds (SD \~0.15 points), beating the TF-IDF MLP
- Word order and compositional context matter more than the pooled view can capture
- Caveats to mention honestly: word dropout only hurt (72.4% → 71.3% → 69.7% for 0.0/0.1/0.2), single seed, embeddings frozen
- Resolution of the section: embeddings are fine; mean-pooling was the mistake

# LLMs

- Switch of paradigm: no task-specific representation at all — instruct a pretrained model
- Model: Qwen2.5-0.5B-Instruct (chosen for local compute; instruction-tuned, so label parsing is reliable)
- Framing: multiple-choice prompt, first letter A/B/C parsed as entailment/neutral/contradiction (show the actual prompt)
- Greedy decoding, 5 stratified folds, 1,000 validation examples per fold for the LLM experiments

## Few-shot prompting can degrade performance

- In-context learning is usually sold as a free win; here it was the opposite:


| Shots | Accuracy | Macro F1 |
| ----- | -------- | -------- |
| 0     | 62.0%    | 0.502    |
| 3     | 42.0%    | 0.309    |
| 6     | 49.6%    | 0.426    |


- Zero-shot won in every single fold, not just on average
- The mechanism, not just the number: the base model predicted neutral 0.0% of the time — NLI collapsed into a binary task
- Demonstrations made the bias worse, not better: contradiction recall fell 94.4% → 25.5% at 3-shot; results swung \~4.5 points depending on which demonstrations were drawn
- Point for the reader: demonstrations change what the model says, not just how well it says it

## 1,000-example fine-tuning beats 440,000-example training

- LoRA on Qwen2.5-0.5B: rank 8, alpha 16, attention projections only, \~0.2% of parameters trained
- One epoch on 1,000 examples per fold (vs \~440,000 for the GRU)
- Result: 62.0% → 83.5% (+21.5 points), beating the GRU's 72.4% by \~11 points
- The mirror image of the few-shot section: fine-tuning fixed exactly what prompting broke — neutral recall went 0.0% → 79.1%, and the model became balanced across classes (macro F1 0.50 → 0.84)
- One-liner: pretraining supplied the language; 1,000 examples supplied the task
- Data efficiency, not raw accuracy, is the argument for the LLM here

## Is the model actually doing natural language inference?

- The swap test: give the model premise and hypothesis in swapped roles
- Scope caveat, stated up front: these stress tests were run on the zero-shot base model only — compute constraints made it impossible to re-run them on the fine-tuned adapters, so they probe the prompting setup, not our best model
- A genuine entailment reasoner should at least respond systematically (entailment should tend to invert); the base model collapsing to \~33% accuracy with a 0.40 flip rate suggests it exploits surface asymmetries of SNLI rather than the logical relation
- Paraphrase test: accuracy drops only \~6.6 points under paraphrasing, but \~50% of predictions flip — the score is stable, the model behind it is not
- OOD test: MultiNLI mismatched validation, -6.6 points
- Message: a single in-distribution accuracy number can hide that the model is fragile in ways the metric never sees; and since the fine-tuned model was never stress-tested, whether fine-tuning fixes this fragility or only hides it remains an open question

# Concluding remarks

- Two kinds of alignment, one theme:
  - aligning the method to the task (mean-pooled embeddings ignored negation; TF-IDF did not)
  - testing whether the model is aligned to the task at all (the swap and paraphrase tests)
- Neither more parameters nor more demonstrations bought task alignment for free; 1,000 targeted examples did
- Practical takeaway: cheap strong baselines first, stress tests after, only then reach for the bigger hammer
- Limitations, stated plainly: 0.5B model, single seed, one demonstration draw, 1,000-example eval subsets
- Future work: score the fine-tuned model on SWAP/PARA, multi-seed variance, selective classification / abstention (Geifman &amp; El-Yaniv, 2017)

# References

- Bowman, S. R., et al. (2015). A large annotated corpus for learning natural language inference. EMNLP. (SNLI)
- Williams, A., Nangia, N., &amp; Bowman, S. R. (2018). A broad-coverage challenge corpus for sentence understanding through inference. NAACL. (MultiNLI)
- Bojanowski, P., et al. (2017). Enriching word vectors with subword information. TACL. (fastText)
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR.
- Liu, J., et al. (2022). What makes good in-context examples for GPT-3? DeeLIO. (demonstration selection/bias)
- Webson, A., &amp; Pavlick, E. (2022). Do prompt-based models really understand the meaning of their prompts? NAACL.
- Geifman, Y., &amp; El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.
- Qwen team (2024). Qwen2.5 technical report.