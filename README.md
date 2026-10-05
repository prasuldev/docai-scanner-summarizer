# DocAI Scanner & Summarizer

Extract text from a document image with OpenCV and Tesseract, summarize the text with OpenAI, and export both to a UTF-8 CSV.

## Requirements

- Python 3.10 or newer
- Tesseract OCR installed separately from the Python dependencies
- A valid OpenAI API key with quota/billing and access to the selected model

## Setup

```sh
git clone https://github.com/prasuldev/docai-scanner-summarizer.git
cd docai-scanner-summarizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

Install Tesseract:

- macOS with Homebrew: `brew install tesseract`
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
- Windows: install a Windows build linked from the [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html), then add its directory to PATH or set `TESSERACT_CMD`.

Check installation with `tesseract --version`.

Copy `.env.example` to `.env`, then set `OPENAI_API_KEY` privately in that file. Alternatively, set it in your shell environment. Existing environment variables take precedence over `.env`. Never commit or paste a real key into code or notebook cells. `.env` and generated outputs are ignored by Git.

`OPENAI_MODEL` defaults to `gpt-4.1-mini`; use a model your account can access. `TESSERACT_CMD` optionally specifies the executable's full path.

## Run

```sh
python docai.py path/to/document.png --output outputs/result.csv
```

The CSV columns are `Image_Name`, `Extracted_Text`, and `Summary`. An existing output is never overwritten; choose a new filename for another run. Errors return a nonzero exit code and are not written into a summary CSV.

Supported input is a single image readable by OpenCV, such as PNG or JPEG. Convert PDF pages to images first. For another OCR language, install the corresponding Tesseract language data and pass `--language`, for example `--language fra`. Use `--model` to override the environment model.

OCR runs locally. Extracted document text is sent to OpenAI for summarization, which may incur API charges. The request uses `store=False`. OCR and summary quality depend on the source document; review important results.

## Notebook

Optionally install Jupyter (`python -m pip install notebook`) and run `jupyter notebook main.ipynb` from the repository root with the same environment. Change the image path in the notebook. It calls the same workflow as the CLI. Clear cell outputs before committing a notebook; they may contain private document data. The old Colab-only notebook has been replaced with this local notebook.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover CSV round-tripping, input validation, missing credentials, safe API failures, incomplete summaries, and output protection. The OCR integration test generates a document image and runs real Tesseract when installed; its OpenAI response is mocked. GitHub Actions installs Tesseract and runs tests on Python 3.10 and 3.12. These tests do **not** verify a live OpenAI request. A valid key and a real successful run are required to verify the complete live workflow.

## Exposed credential cleanup

The previously committed credential and stale error outputs have been removed from the current files. **Revoke the exposed key in your OpenAI account and create a replacement.** Removing it in a new commit does not remove it from Git history, forks, or caches. No history rewrite is performed by this repair.

## Files

- `docai.py`: reusable workflow and command-line entry point
- `main.ipynb`: optional notebook using that workflow
- `requirements.txt`: plain-text runtime dependencies
- `.env.example`: configuration template without a key
- `tests/`: offline tests plus real OCR integration test

Author: Prasuldev C P
