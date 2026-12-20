# Land-Use Classification of Satellite Images With a CNN: Deep Learning Project

Project 4 of the AI Mastery Capstone (Deep Learning Systems). A convolutional neural network (PyTorch) classifies 64 × 64 Sentinel-2 satellite image patches into 10 land-use classes. One controlled experiment compares the baseline CNN with the same network plus dropout (p = 0.5) in its classifier, each trained with three seeds.

**Dataset:** EuroSAT, RGB version (Helber et al., 2019, MIT licence): 27,000 labelled images, 10 classes. Original source: https://github.com/phelber/EuroSAT (Zenodo record https://zenodo.org/record/7711810).

## Getting the data

The dataset is not stored in this repository (about 90 MB zipped). The notebook downloads it automatically on the first run:

```python
torchvision.datasets.EuroSAT(root="data", download=True)
```

torchvision fetches `EuroSAT.zip` (the RGB version) from the TorchGeo mirror on Hugging Face and checks its MD5 checksum. To set it up by hand, download `EuroSAT.zip` from Zenodo and unzip it so that the ten class folders are in `data/eurosat/2750/`.

## Files

- `deep_learning.ipynb`: the full workflow, from loading and inspecting the data to training, evaluation and error analysis
- `module_summary.pdf`: the written report with citations, in APA 7 student-paper layout
- `module_summary.docx`: Word version of the same report
- `report/`: the report text (`report_content.py`) and the course APA 7 template, and the script that fills the template and exports the PDF with Pages on macOS (`.venv/bin/python report/apa_report.py .`)
- `figures/`: figures saved by the notebook
- `results/`: metrics and training histories saved by the notebook (CSV/JSON)
- `requirements.txt`: exact package versions (`pip freeze`)

## How to run

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook deep_learning.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**. A full run trains six models and takes about 12–15 minutes on an Apple M-series GPU (MPS); it also runs on CUDA or, more slowly, on the CPU. Built and tested with Python 3.15 and PyTorch 2.16.
