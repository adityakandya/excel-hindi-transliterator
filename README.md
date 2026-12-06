# Indian Name & Excel Transliterator

A public Streamlit application that converts Roman/English-script Indian names and text fields into Hindi (Devanagari). The application performs inference locally on the app host; it does not send workbook text to a translation API.

## Two modes

1. **A/c Name only** — auto-detects the `A/c Name` column (or allows the user to choose another column) and transliterates that column only.
2. **All text fields** — auto-suggests columns containing English text and lets the user choose the columns to process. Numeric/date columns are excluded from the initial suggestions.

For the supplied workbook, the app detects headers on row 3 and suggests these columns for All Text Fields:

- A/c Name
- Location
- Bill No. (only alphabetic parts of entries such as `Jhumki`, `Nagad Jama1`, `Gold 1` are transliterated)
- City
- Address
- Narration

The app preserves the other columns, header row, formulas, blank cells, punctuation and spaces. It skips formula cells and the row labelled `Totals`. Empty worksheets remain in the workbook. The app processes one selected worksheet at a time.

## Transliteration rules

- `s/o`, `d/o` and `w/o` are retained exactly as typed.
- Punctuation, commas, spacing and numeric prefixes/suffixes are retained (for example `Jama1` keeps `1`, and `6000Nahi` keeps `6000`).
- Relationship markers `s/o`, `d/o` and `w/o` are retained exactly as typed.
- Explicitly configured account codes such as `THP`, `BGM`, `JM` and `Rs` are retained regardless of case. Other uppercase names (for example `RAHUL`) are transliterated.
- `P48` and `P26`-style short uppercase-plus-digit identifiers are retained.
- Common city-name overrides are in `CUSTOM_DICTIONARY` inside `app.py`.
- A spelling review table is displayed before writing the workbook. The user can edit a Hindi spelling once and apply it to all occurrences of that English word.

Transliteration is a prediction, not identity verification. Names and village names can have multiple legitimate spellings; review the spelling table before downloading.

## Model

The app uses `IB-Emper/hindi-translit-v3`, a Hindi romanization-to-Devanagari model. The model weights (`best.pt`, approximately 60 MB) are downloaded at first startup from Hugging Face and then used locally on the Streamlit host. No Hugging Face inference API is called and workbook text is not sent to Hugging Face.

The model card declares an MIT license. It reports 62.5% top-1 and 77.0% top-3 accuracy on the Dakshina Hindi transliteration test set under its beam-search/LM-rescoring evaluation setup. Those figures are not a guarantee for personal names, local surnames or this app's simpler standalone decoder. Review the suggested spellings before downloading.

Model card: https://huggingface.co/IB-Emper/hindi-translit-v3

The local model architecture is in `model.py` and is adapted from the model repository. Keep its attribution notice when modifying or redistributing the project.

## Run locally

Python 3.12 is recommended (3.11 is also suitable).

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies and run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit, normally `http://localhost:8501`.

## Deploy free on Streamlit Community Cloud

1. Create a GitHub repository, for example `excel-hindi-transliterator`.
2. Upload `app.py`, `model.py`, `requirements.txt`, `README.md` and `.gitignore` to the repository root. Do not upload customers' Excel files.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app** and choose the repository and `main` branch.
5. Set the main file path to `app.py`.
6. In **Advanced settings**, select Python **3.12** (or 3.11).
7. Deploy. The first start downloads the model weights from Hugging Face. Subsequent use in the same running app can reuse the cached model.
8. Share the generated `https://<your-app-name>.streamlit.app` URL. The app itself does not require the user to sign in.

Streamlit Community Cloud is free, but has CPU/memory limits and may throttle or restart apps that exceed its resource limits. The model is loaded into memory, so test the first deployment and a representative 1,000-row workbook before sharing it widely. See https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app.

## Privacy and limitations

- Uploaded workbooks are processed by the Streamlit-hosted app. The code does not write uploaded files to permanent storage, but the host receives and processes the file in memory.
- The model weights are fetched from Hugging Face. Workbook contents are not sent to Hugging Face.
- Do not use the public app for confidential or sensitive personal data unless the hosting and data-handling arrangement is acceptable to you.
- Input format: `.xlsx` only; maximum upload size 10 MB.
- The app processes one selected worksheet per run. Other worksheets are retained unchanged.
- Regular workbook cell formatting, formulas and other sheets are retained to the extent supported by OpenPyXL. Complex Excel features (for example some embedded objects, signatures, external connections or advanced drawings) should be tested separately.
- The model is a general Hindi transliteration predictor, not a verified name registry. The editable spelling review is important for account names and village names.
