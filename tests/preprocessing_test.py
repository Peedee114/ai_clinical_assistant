import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.nlp.preprocessing_pipeline import ClinicalTextPreprocessor

def main() -> None:
    sample_note = """
    Pt w/ HTN, DM and SOB. BP was 150/95.
    Pt says CP started 2 days ago!!! Hx of CAD.
    """

    preprocessor = ClinicalTextPreprocessor()
    result = preprocessor.preprocess(sample_note)

    print("\n--- CLEANED TEXT ---")
    print(result["cleaned_text"])

    print("\n--- LOWERCASED TEXT ---")
    print(result["lowercased_text"])

    print("\n--- NORMALIZED TEXT ---")
    print(result["normalized_text"])

    print("\n--- SENTENCES ---")
    print(result["sentences"])

    print("\n--- TOKENS ---")
    print(result["tokens"])

    print("\n--- TOKENS WITHOUT PUNCTUATION ---")
    print(result["tokens_no_punct"])


if __name__ == "__main__":
    main()