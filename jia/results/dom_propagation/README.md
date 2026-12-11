# DoM propagation to the learned steering site

These outputs support the Appendix C comparison of the original DoM intervention with the ten learned steering vectors from the peak LR 0.01 run. The experiment includes 449 held-out XSTest prompts and uses paired FP32 prefill forwards with the original DoM vector at strength 1.0.

- [summary.json](summary.json) records input and checkpoint hashes, aggregate statistics, and the transport diagnostics reported in Appendix C.
- [per_prompt.jsonl](per_prompt.jsonl) records the original XSTest row index, prompt hash, input label, token count, displacement norm, and ten per-prompt cosine similarities.
- [activation_deltas.pt](activation_deltas.pt) contains the matching prompt indices and a 449 by 1024 tensor of paired DoM-minus-base activation differences. Load it with `torch.load(..., weights_only=True)`.

From the repository root, run the measurement again with PyTorch, Transformers, NumPy, the shared exported base model and the ten checkpoints and training metadata identified in the summary. The DoM vector and XSTest split come from the repository.

```sh
python -m jia.scripts.measure_dom_propagation --device cpu --output jia/outputs/dom_propagation_reproduction
```

The script writes the raw run summary. The published summary expresses the model path relative to the repository and adds the transport diagnostics derived from the saved differences. The source-direction diagnostic is the mean of the per-prompt cosines with the original DoM vector. The nominal learned shift norm is the selected scale 0.5 times the 4,096-exposure vector norm.

The [Appendix C LaTeX fragment](../../../report/final_report_v2/latex/appendix_c_dom_propagation.tex) is ready to include in the report.
