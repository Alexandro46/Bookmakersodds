# Code origins and attribution notes

This file is a working provenance register. The final SIAM paper appendix must contain the complete declaration required by the ADA project rules; this file does not replace that appendix.

| File(s) | Current provenance record | Student action |
|---|---|---|
| `code/data_processing.py`, `code/metrics.py`, `code/model_features.py` | Functions were extracted/refactored from the repository's pre-existing `analyze_data.py`. ChatGPT (OpenAI) assisted with splitting them into modules. | Confirm and state who originally wrote the logic in `analyze_data.py`; if it was copied or AI-generated, identify the original source/tool and licence where applicable. |
| `code/reporting.py`, `code/helpers.py`, `code/03_model.py`, `code/04_figures.py` | Drafted/refactored with ChatGPT (OpenAI) assistance for the modular pipeline and reporting/figure stages. | Review, understand and verify every line; declare ChatGPT and these tasks in the paper appendix. |
| `code/02_clean.ipynb`, `code/03_model.ipynb`, `code/04_figures.ipynb` | Stage notebooks structured with ChatGPT (OpenAI) assistance around the project's existing analysis procedures. | Declare this assistance in the paper appendix. |
| `analyze_data.py`, `download_data.py` | Backwards-compatible wrappers drafted with ChatGPT (OpenAI) assistance; they delegate to the modular implementation. | Declare this assistance in the paper appendix. |
| `robust_analysis.py` | Renamed from the pre-existing extensionless `robust_analysis` file; ChatGPT assisted only with filename/import-path adaptation. | Confirm who wrote the original robustness code and cite any external source/licence. |
| `code/01_get_data.py` | Pre-existing project downloader retained as the stage-1 entry point. | Confirm original authorship/source and declare any prior AI or external assistance used to create it. |
| `robust_analysis.py` and the original `analyze_data.py` logic | Present in the repository before this refactor. | Do not claim authorship unless accurate. Any reused code not written by the student must be identified in source comments and the appendix. |

## Minimum AI declaration for the paper appendix

Adapt this wording to the actual work performed and add every other generative tool/code assistant used:

> ChatGPT (OpenAI) was used to help debug the Python environment, reorganise the repository into separate reproducible stages, refactor existing analysis functions into modules, draft orchestration/wrapper scripts and stage notebooks, write/update documentation, and configure automated smoke checks. The author reviewed and remains responsible for the correctness, interpretation and reproducibility of all code and results.

This declaration does not establish the provenance of code that existed before this refactor. The student must identify the original author/source and licence for that code.
