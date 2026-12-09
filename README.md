# On Clinical Transferability of Medical Foundation Models: Beyond Malignancy Prediction in Cancer Imaging

Code and results for the MIDL 2027 submission (Lukas Sekinger and Kaisar Kushibar, under review). Frozen nnFoundation, CoM³eT, and FMCIB features are compared with WORC radiomics on Lipo, Desmoid, Liver, GIST, CRLM, and Melanoma.

Paper tables: `Results/benchmark_summary/`.

| Method | Results |
| --- | --- |
| nnFoundation CNN / ViT linear probe ± PCA | `Results/nnFoundation/MLP_Results` |
| WORC AutoML on nnFoundation features | `Results/nnFoundation/nnFoundation-WORC` |
| CoM³eT slice aggregation ± PCA | `Results/COMET/Slideaggregation/MLP_Results` |
| CoM³eT MIL ± PCA | `Results/COMET/MIL/MIL_Results` |
| FMCIB linear probe ± PCA | `Results/fmcib/MLP_Results` |
| FMCIB original head ± PCA | `Results/fmcib/paper_architecture` |
| WORC radiomics | `Results/WORC/pastperformance` |

Not reported: `Results/nnFoundation/finetune`, `Results/COMET/Finetune`, `Results/COMET/Slideaggregation_3slice_channels`.

Training code is under `experiments/`. Imaging stays in `data/worc/`. Python `>=3.10,<3.12`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Rebuild the tables with `scripts/run_worc_method_benchmark.py` and `scripts/analyze_paired_auc_benchmark.py`.
