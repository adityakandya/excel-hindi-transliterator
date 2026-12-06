from __future__ import annotations

import hashlib
import io
import re
from typing import Iterable

import openpyxl
import streamlit as st
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from openpyxl.cell.cell import MergedCell
from openpyxl.utils import get_column_letter

from model import BOS, EOS, PAD, UNK, load_checkpoint


# ============================================================
# APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Indian Name & Excel Transliterator",
    page_icon="🔤",
    layout="wide",
)

MAX_UPLOAD_MB = 10
MAX_UNIQUE_WORDS = 3000
MAX_PREVIEW_ROWS = 12
MODEL_REPO = "IB-Emper/hindi-translit-v3"
MODEL_REVISION = "main"

# Keep these markers exactly as typed in the source workbook.
RELATIONSHIP_MARKERS = {"s/o", "d/o", "w/o"}

# Abbreviations that appear in the supplied sample workbook.
# Add other account-specific codes here if they must remain in Latin script.
PROTECTED_TERMS = {"thp", "bgm", "jm", "rs"}

# Optional corrections. These take priority over model predictions.
# Add preferred city/name spellings as lowercase English keys.
CUSTOM_DICTIONARY = {
    "bangalore": "बेंगलुरु",
    "bengaluru": "बेंगलुरु",
    "bombay": "मुंबई",
    "mumbai": "मुंबई",
    "madras": "चेन्नई",
    "chennai": "चेन्नई",
    "calcutta": "कोलकाता",
    "kolkata": "कोलकाता",
    "delhi": "दिल्ली",
    "hyderabad": "हैदराबाद",
    "pune": "पुणे",
    "jaipur": "जयपुर",
    "ahmedabad": "अहमदाबाद",
    "lucknow": "लखनऊ",
    "indore": "इंदौर",
    "bhopal": "भोपाल",
    "surat": "सूरत",
    "patna": "पटना",
    "begumganj": "बेगमगंज",
}

# A relationship marker is matched as one token. The remaining pattern catches
# alphanumeric chunks so suffixes such as the "1" in "Jama1" stay attached.
TOKEN_PATTERN = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:s/o|d/o|w/o)(?![A-Za-z0-9])|[A-Za-z0-9]+"
)

EXPECTED_HEADER_NAMES = {
    "a c name", "account name", "account holder name", "customer name",
    "party name", "location", "mobile", "phone", "bill no", "date",
    "total", "due date", "days", "total dr", "total cr", "city",
    "address", "narration",
}

ACCOUNT_NAME_HEADERS = {
    "a c name", "account name", "account holder name", "name of account",
    "customer name", "party name",
}

# These header types are not included automatically in All Text Fields.
# Bill No. is intentionally NOT excluded: the sample has text labels there
# (e.g. Jhumki, Nagad Jama, Gold) alongside numeric bill numbers.
EXCLUDED_HEADER_PATTERNS = [
    r"\bmobile\b", r"\bphone\b", r"\bdate\b", r"\bamount\b",
    r"\btotal\b", r"\bdue date\b", r"\bdays?\b", r"\bdebit\b",
    r"\bcredit\b", r"\bdr\b", r"\bcr\b", r"\bbalance\b",
    r"\bqty\b", r"\bquantity\b", r"\brate\b", r"\bpincode\b",
    r"\bpin code\b", r"\bgst\b", r"\bserial no\b",
]

SUMMARY_LABELS = {"total", "totals", "grand total", "subtotal", "sub total"}


# ============================================================
# MODEL LOADING AND INFERENCE
# ============================================================

@st.cache_resource(show_spinner="Downloading and loading the Hindi transliteration model...")
def load_transliteration_model():
    """Download model weights once, then keep the model in memory."""
    torch.set_num_threads(2)
    checkpoint_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="best.pt",
        revision=MODEL_REVISION,
    )
    model, tokenizer, _extra = load_checkpoint(
        checkpoint_path,
        map_location="cpu",
    )
    model.eval()
    return model, tokenizer


def _length_normalized_score(score: float, token_count: int) -> float:
    length = max(1, token_count - 1)
    penalty = ((5.0 + length) / 6.0) ** 0.6
    return score / penalty


def beam_transliterate_word(word: str, beam_width: int = 4) -> str:
    """CPU beam decoder for one romanized Hindi word."""
    model, tokenizer = load_transliteration_model()
    source_ids = tokenizer.encode(word.lower(), max_len=64)
    source = torch.tensor([source_ids], dtype=torch.long)

    with torch.inference_mode():
        memory, memory_padding = model.encode_src(source)
        beams: list[tuple[list[int], float]] = [([BOS], 0.0)]

        for _step in range(32):
            candidates: list[tuple[list[int], float]] = []

            for sequence, cumulative_score in beams:
                if sequence[-1] == EOS:
                    candidates.append((sequence, cumulative_score))
                    continue

                target = torch.tensor([sequence], dtype=torch.long)
                logits = model.decode_step(
                    memory,
                    memory_padding,
                    target,
                )[0, -1, :]

                log_probabilities = F.log_softmax(logits, dim=-1)
                log_probabilities[PAD] = float("-inf")
                log_probabilities[BOS] = float("-inf")

                top_count = min(beam_width, log_probabilities.numel())
                values, indices = torch.topk(log_probabilities, k=top_count)

                for value, index in zip(values.tolist(), indices.tolist()):
                    candidates.append((
                        sequence + [int(index)],
                        cumulative_score + float(value),
                    ))

            if not candidates:
                break

            candidates.sort(
                key=lambda item: _length_normalized_score(
                    item[1], len(item[0])
                ),
                reverse=True,
            )
            beams = candidates[:beam_width]

            if all(sequence[-1] == EOS for sequence, _score in beams):
                break

        if not beams:
            return word

        best_sequence, _best_score = max(
            beams,
            key=lambda item: _length_normalized_score(
                item[1], len(item[0])
            ),
        )
        # Fall back instead of exposing malformed output if decoding did not
        # finish with EOS or emitted an unknown-token marker.
        if best_sequence[-1] != EOS or UNK in best_sequence[1:]:
            return word
        result = tokenizer.decode(best_sequence[1:]).strip()
        if not result or len(result) > max(12, len(word) * 3):
            return word
        return result


@st.cache_data(max_entries=20000, show_spinner=False)
def transliterate_base_word(word: str) -> str:
    """Cached transliteration for a lowercase alphabetic word."""
    normalized = word.lower()
    if normalized in CUSTOM_DICTIONARY:
        return CUSTOM_DICTIONARY[normalized]
    return beam_transliterate_word(normalized)


# ============================================================
# TEXT TOKENIZATION AND PROTECTION
# ============================================================

def transliteration_base(token: str) -> str | None:
    """Return the alphabetic part to transliterate, or None to preserve it."""
    lower = token.lower()

    if lower in RELATIONSHIP_MARKERS or lower in PROTECTED_TERMS:
        return None
    if token.isdigit():
        return None

    # Keep one-letter initials unchanged. All-uppercase names (e.g. RAHUL)
    # are still transliterated; only explicitly configured codes are protected.
    if len(token) == 1 and token.isalpha():
        return None

    # Keep short uppercase + digit identifiers such as P48 and P26 intact.
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", token)
    if match:
        letters, _digits = match.groups()
        if letters.isupper() and len(letters) <= 3:
            return None
        return letters.lower() if len(letters) > 1 else None

    # Also handle a digit prefix, e.g. 6000Nahi -> 6000 + नहीं.
    prefix_match = re.fullmatch(r"(\d+)([A-Za-z]+)", token)
    if prefix_match:
        _digits, letters = prefix_match.groups()
        return letters.lower() if len(letters) > 1 else None

    if token.isalpha():
        return lower

    return None


def collect_transliterable_words(text: str) -> set[str]:
    words: set[str] = set()
    for match in TOKEN_PATTERN.finditer(text):
        base = transliteration_base(match.group(0))
        if base:
            words.add(base)
    return words


def replace_text_tokens(text: str, translations: dict[str, str]) -> str:
    """Replace words only; punctuation, spaces, markers and numbers stay put."""
    def replace_match(match: re.Match) -> str:
        original = match.group(0)
        base = transliteration_base(original)
        if not base:
            return original

        translated = translations.get(base, translations.get(base.lower()))
        if not translated:
            return original

        # Preserve numeric suffixes/prefixes: Jama1 -> जमा1, 6000Nahi -> 6000नहीं.
        suffix_match = re.fullmatch(r"([A-Za-z]+)(\d+)", original)
        if suffix_match:
            return translated + suffix_match.group(2)
        prefix_match = re.fullmatch(r"(\d+)([A-Za-z]+)", original)
        if prefix_match:
            return prefix_match.group(1) + translated
        return translated

    return TOKEN_PATTERN.sub(replace_match, text)


# ============================================================
# WORKBOOK STRUCTURE DETECTION
# ============================================================

def normalize_header(value) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def detect_header_row(worksheet) -> int:
    """Find the most likely header row; works with title rows above headers."""
    scan_limit = min(max(worksheet.max_row, 1), 30)
    best_row = 1
    best_score = -1

    for row_number in range(1, scan_limit + 1):
        values = [
            worksheet.cell(row=row_number, column=col).value
            for col in range(1, worksheet.max_column + 1)
        ]
        nonempty = [value for value in values if value is not None]
        normalized = [normalize_header(value) for value in nonempty]
        header_matches = sum(name in EXPECTED_HEADER_NAMES for name in normalized)
        score = header_matches * 10 + min(len(nonempty), 20) * 0.1

        if score > best_score:
            best_score = score
            best_row = row_number

    if best_score >= 10:
        return best_row

    # Generic fallback: first row containing at least two non-empty cells.
    for row_number in range(1, scan_limit + 1):
        nonempty_count = sum(
            worksheet.cell(row=row_number, column=col).value is not None
            for col in range(1, worksheet.max_column + 1)
        )
        if nonempty_count >= 2:
            return row_number

    return 1


def find_account_name_column(worksheet, header_row: int) -> int | None:
    for col in range(1, worksheet.max_column + 1):
        header = normalize_header(
            worksheet.cell(row=header_row, column=col).value
        )
        if header in ACCOUNT_NAME_HEADERS:
            return col
    return None


def is_summary_row(worksheet, row_number: int) -> bool:
    # In the sample, the totals row is labelled "Totals" in column A.
    for col in range(1, min(worksheet.max_column, 4) + 1):
        value = worksheet.cell(row=row_number, column=col).value
        if isinstance(value, str) and normalize_header(value) in SUMMARY_LABELS:
            return True
    return False


def has_english_content(value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    return bool(collect_transliterable_words(value))


def header_is_protected(header_value) -> bool:
    header = normalize_header(header_value)
    return any(re.search(pattern, header) for pattern in EXCLUDED_HEADER_PATTERNS)


def column_display_labels(worksheet, header_row: int) -> dict[str, int]:
    labels: dict[str, int] = {}
    for col in range(1, worksheet.max_column + 1):
        raw_header = worksheet.cell(row=header_row, column=col).value
        header = str(raw_header).strip() if raw_header is not None else "Unnamed column"
        label = f"{get_column_letter(col)} — {header}"
        labels[label] = col
    return labels


def suggest_text_columns(worksheet, header_row: int) -> list[int]:
    suggestions = []
    for col in range(1, worksheet.max_column + 1):
        header_value = worksheet.cell(row=header_row, column=col).value
        if header_is_protected(header_value):
            continue

        found_text = False
        for row in range(header_row + 1, worksheet.max_row + 1):
            if is_summary_row(worksheet, row):
                continue
            value = worksheet.cell(row=row, column=col).value
            if has_english_content(value):
                found_text = True
                break

        if found_text:
            suggestions.append(col)
    return suggestions


def populated_worksheet_names(workbook) -> list[str]:
    names = []
    for worksheet in workbook.worksheets:
        found_value = False
        for row in worksheet.iter_rows():
            if any(cell.value is not None for cell in row):
                found_value = True
                break
        if found_value:
            names.append(worksheet.title)
    return names


def collect_target_cells(worksheet, header_row: int, columns: Iterable[int]):
    targets = []
    unique_words: set[str] = set()

    for row_number in range(header_row + 1, worksheet.max_row + 1):
        if is_summary_row(worksheet, row_number):
            continue

        for col in columns:
            cell = worksheet.cell(row=row_number, column=col)
            if isinstance(cell, MergedCell):
                continue
            if cell.data_type == "f":
                continue
            if not isinstance(cell.value, str) or not cell.value.strip():
                continue

            words = collect_transliterable_words(cell.value)
            if words:
                targets.append((row_number, col, cell.value))
                unique_words.update(words)

    return targets, unique_words


# ============================================================
# STREAMLIT UI
# ============================================================

st.title("Indian Name & Excel Transliterator")
st.write(
    "Convert English-script Indian names and text fields into Hindi (Devanagari) "
    "while retaining the workbook's other data."
)

with st.expander("Translation rules", expanded=False):
    st.markdown(
        """
        - **A/c Name only:** processes only the detected A/c Name column.
        - **All text fields:** suggests every text-bearing column and lets you adjust the selection.
        - `s/o`, `d/o`, and `w/o` remain unchanged.
        - Punctuation, commas, spacing, numeric strings, formulas, dates and totals rows are preserved.
        - Configured account codes such as `THP`, `BGM`, `JM` and `Rs`, plus identifiers such as `P48` and `P26`, are protected. Other uppercase names are transliterated.
        - Column headings are not translated.
        """
    )

uploaded_file = st.file_uploader(
    "Upload Excel workbook (.xlsx)",
    type=["xlsx"],
    help=f"Maximum file size: {MAX_UPLOAD_MB} MB",
)

if uploaded_file is None:
    st.info("Upload your Excel workbook to begin.")
    st.stop()

if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"The file exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    st.stop()

file_bytes = uploaded_file.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()

try:
    preview_workbook = openpyxl.load_workbook(
        io.BytesIO(file_bytes),
        data_only=False,
        keep_links=True,
    )
except Exception as exc:
    st.error(f"Unable to read this workbook: {exc}")
    st.stop()

sheet_names = populated_worksheet_names(preview_workbook)
if not sheet_names:
    st.error("No populated worksheets were found in this workbook.")
    st.stop()

selected_sheet_name = st.selectbox(
    "Worksheet to process",
    sheet_names,
    help="Other worksheets, including empty worksheets, are retained unchanged.",
)
worksheet = preview_workbook[selected_sheet_name]

suggested_header_row = detect_header_row(worksheet)
header_row = int(st.number_input(
    "Header row",
    min_value=1,
    max_value=max(1, worksheet.max_row),
    value=suggested_header_row,
    step=1,
    help="Automatically detected from the worksheet. Change it if needed.",
))

column_labels = column_display_labels(worksheet, header_row)
label_to_col = column_labels
label_list = list(column_labels.keys())
col_to_label = {value: key for key, value in label_to_col.items()}

mode = st.radio(
    "Choose transliteration mode",
    ["A/c Name only", "All text fields"],
    horizontal=True,
)

if mode == "A/c Name only":
    detected_account_col = find_account_name_column(worksheet, header_row)
    default_index = (
        label_list.index(col_to_label[detected_account_col])
        if detected_account_col in col_to_label else 0
    )
    account_label = st.selectbox(
        "A/c Name column",
        label_list,
        index=default_index,
        help="The app detects the A/c Name header automatically; you can override it.",
    )
    selected_columns = [label_to_col[account_label]]
else:
    suggested_columns = suggest_text_columns(worksheet, header_row)
    default_labels = [col_to_label[col] for col in suggested_columns]
    selected_labels = st.multiselect(
        "Text columns to transliterate",
        options=label_list,
        default=default_labels,
        help=(
            "For your sample workbook, the suggested fields are A/c Name, Location, "
            "Bill No., City, Address and Narration. Numeric/date fields are excluded automatically."
        ),
    )
    selected_columns = [label_to_col[label] for label in selected_labels]

if not selected_columns:
    st.warning("Select at least one column to continue.")
    st.stop()

# Preview a few source rows for the selected columns.
preview_data = []
for row_number in range(header_row + 1, min(worksheet.max_row, header_row + 6) + 1):
    if is_summary_row(worksheet, row_number):
        continue
    record = {"Excel row": row_number}
    for col in selected_columns:
        record[col_to_label[col]] = worksheet.cell(row=row_number, column=col).value
    preview_data.append(record)

st.caption(
    f"Detected header row: {header_row} · "
    f"Selected worksheet: {selected_sheet_name} · "
    f"Selected columns: {len(selected_columns)}"
)
with st.expander("Preview selected input fields", expanded=False):
    st.dataframe(preview_data, use_container_width=True, hide_index=True)

# Reset a pending job whenever the upload or settings change.
current_signature = (
    file_hash,
    selected_sheet_name,
    header_row,
    mode,
    tuple(selected_columns),
)
if st.session_state.get("job_signature") != current_signature:
    for key in ("job_signature", "word_rows", "job_file_bytes", "job_sheet", "job_header", "job_columns", "output_bytes"):
        st.session_state.pop(key, None)

if st.button("Generate Hindi preview", type="primary", use_container_width=True):
    targets, unique_words = collect_target_cells(
        worksheet,
        header_row,
        selected_columns,
    )

    if not targets:
        st.warning("No translatable English text was found in the selected fields.")
        st.stop()

    if len(unique_words) > MAX_UNIQUE_WORDS:
        st.error(
            f"This selection contains {len(unique_words):,} unique words. "
            f"The limit for one run is {MAX_UNIQUE_WORDS:,}. Narrow the selected columns or split the file."
        )
        st.stop()

    progress = st.progress(0.0)
    status = st.empty()
    word_rows = []

    try:
        for index, word in enumerate(sorted(unique_words), start=1):
            suggestion = transliterate_base_word(word)
            source = "Custom dictionary" if word in CUSTOM_DICTIONARY else "Model"
            word_rows.append({
                "English word": word,
                "Hindi spelling": suggestion,
                "Source": source,
            })
            progress.progress(index / max(1, len(unique_words)))
            status.write(f"Preparing word {index:,} of {len(unique_words):,}...")

        st.session_state["job_signature"] = current_signature
        st.session_state["word_rows"] = word_rows
        st.session_state["job_file_bytes"] = file_bytes
        st.session_state["job_sheet"] = selected_sheet_name
        st.session_state["job_header"] = header_row
        st.session_state["job_columns"] = selected_columns
        st.session_state.pop("output_bytes", None)
        status.success("Preview is ready. Review or correct spellings below.")

    except Exception as exc:
        status.error("The transliteration model could not complete the preview.")
        st.exception(exc)

if st.session_state.get("job_signature") == current_signature and st.session_state.get("word_rows"):
    st.subheader("Review Hindi spellings")
    st.write(
        "Edit any Hindi spelling below. A correction is applied to every occurrence "
        "of that English word in the selected columns."
    )

    # Pass a DataFrame so the return type is consistently a DataFrame
    # across Streamlit versions.
    import pandas as pd
    edited_rows = st.data_editor(
        pd.DataFrame(st.session_state["word_rows"]),
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "English word": st.column_config.TextColumn(
                "English word",
                disabled=True,
            ),
            "Hindi spelling": st.column_config.TextColumn(
                "Hindi spelling (editable)",
            ),
            "Source": st.column_config.TextColumn(
                "Source",
                disabled=True,
            ),
        },
        key=(
            "transliteration_editor_"
            + hashlib.sha256(repr(current_signature).encode("utf-8")).hexdigest()[:12]
        ),
    )

    # Show sample full-cell output using current edits.
    edited_records = (
        edited_rows.to_dict(orient="records")
        if hasattr(edited_rows, "to_dict")
        else list(edited_rows)
    )
    edited_map = {
        str(row["English word"]).lower(): str(row["Hindi spelling"])
        for row in edited_records
        if row.get("English word") is not None
        and row.get("Hindi spelling") is not None
    }

    st.subheader("Full-cell preview")
    preview_wb = openpyxl.load_workbook(
        io.BytesIO(st.session_state["job_file_bytes"]),
        data_only=False,
        keep_links=True,
    )
    preview_ws = preview_wb[st.session_state["job_sheet"]]
    full_preview = []
    for row_number in range(
        st.session_state["job_header"] + 1,
        preview_ws.max_row + 1,
    ):
        if is_summary_row(preview_ws, row_number):
            continue
        for col in st.session_state["job_columns"]:
            value = preview_ws.cell(row=row_number, column=col).value
            if isinstance(value, str) and value.strip():
                translated = replace_text_tokens(value, edited_map)
                if translated != value:
                    full_preview.append({
                        "Excel row": row_number,
                        "Field": col_to_label.get(col, get_column_letter(col)),
                        "English": value,
                        "Hindi preview": translated,
                    })
            if len(full_preview) >= MAX_PREVIEW_ROWS:
                break
        if len(full_preview) >= MAX_PREVIEW_ROWS:
            break

    st.dataframe(full_preview, use_container_width=True, hide_index=True)

    if st.button("Apply spellings and prepare Excel", use_container_width=True):
        try:
            output_workbook = openpyxl.load_workbook(
                io.BytesIO(st.session_state["job_file_bytes"]),
                data_only=False,
                keep_links=True,
            )
            output_ws = output_workbook[st.session_state["job_sheet"]]
            changed_cells = 0

            for row_number in range(
                st.session_state["job_header"] + 1,
                output_ws.max_row + 1,
            ):
                if is_summary_row(output_ws, row_number):
                    continue

                for col in st.session_state["job_columns"]:
                    cell = output_ws.cell(row=row_number, column=col)
                    if isinstance(cell, MergedCell) or cell.data_type == "f":
                        continue
                    if not isinstance(cell.value, str) or not cell.value.strip():
                        continue

                    translated_value = replace_text_tokens(cell.value, edited_map)
                    if translated_value != cell.value:
                        cell.value = translated_value
                        changed_cells += 1

            output = io.BytesIO()
            output_workbook.save(output)
            st.session_state["output_bytes"] = output.getvalue()
            st.session_state["changed_cells"] = changed_cells
            st.success(f"Workbook ready. Updated {changed_cells:,} cells.")

        except Exception as exc:
            st.error(f"Unable to prepare the output workbook: {exc}")

    if st.session_state.get("output_bytes"):
        st.download_button(
            "Download Hindi Excel workbook",
            data=st.session_state["output_bytes"],
            file_name="hindi_transliterated.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )

st.divider()
st.caption(
    "The model weights are downloaded from Hugging Face on first startup. "
    "Transliteration itself runs on this app's CPU; workbook text is not sent to a translation API."
)
