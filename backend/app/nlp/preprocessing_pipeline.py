import re
from typing import Dict, List

import nltk
import spacy

def ensure_nltk_resources() -> None:
    """Ensure that necessary NLTK resources are downloaded."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')


class ClinicalTextPreprocessor:
    def __init__(self) -> None:
        ensure_nltk_resources()

        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            self.nlp = spacy.blank("en")
        
        self.abbreviation_map: Dict[str, str] = {
            "htn": "hypertension",
            "dm": "diabetes mellitus",
            "sob": "shortness of breath",
            "cp": "chest pain",
            "hx": "history",
            "tx": "treatment",
            "rx": "prescription",
            "bp": "blood pressure",
            "hr": "heart rate",
            "mi": "myocardial infarction",
            "cad": "coronary artery disease",
        }

    def clean_text(self,text: str) -> str:
        """Clean clinical text by removing unwanted characters and normalizing whitespace."""
        if not text:
            return ""
        text = text.replace("\n", " ").replace("\r", " ")

        # remove special characters or symbols but keep common clinical punctuation
        text = re.sub(r"[^a-zA-Z0-9\s.,;:/()\-]", "", text)

        # normalize repeated spaces
        text = re.sub(r"\s+", " ", text)

         # fix spacing before punctuation
        text = re.sub(r"\s+([.,;:])", r"\1", text)

        return text.strip()
    
    def to_lowercase(self, text:str) -> str:
        """Convert text to lowercase."""
        return text.lower()
    
    def expand_medical_abbreviations(self, text: str) -> str:
        """Expand common medical abbreviations in the text."""
        words = text.split()
        expanded_words = []

        for word in words:
            stripped_word =  re.sub(r"[^\w]", "", word.lower())

            if stripped_word  in self.abbreviation_map:
                replacement = self.abbreviation_map[stripped_word]  

                # preserve punctuation attached to word
                prefix = re.match(r"^\W*", word)
                suffix = re.search(r"\W*$", word)

                prefix_text = prefix.group(0) if prefix else ""
                suffix_text = suffix.group(0) if suffix else ""

                expanded_words.append(f"{prefix_text}{replacement}{suffix_text}")
            else:
                expanded_words.append(word)

        return " ".join(expanded_words)
    
    def sentence_tokenize(self, text: str) -> List[str]:
        """Tokenize text into sentences."""
        return nltk.sent_tokenize(text)
    
    def word_tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        doc = self.nlp(text)
        return [token.text for token in doc if not token.is_space]

    
    def word_tokenize_no_punct(self, text: str) -> List[str]:
        """Tokenize text into words while removing punctuation."""
        doc = self.nlp(text)
        return [token.text for token in doc if not token.is_space and not token.is_punct]
    
    def preprocess(self, text: str) -> Dict[str, str | List[str]]:
        """Run the full preprocessing pipeline on the input text."""
        cleaned = self.clean_text(text)
        lowered = self.to_lowercase(cleaned)
        expanded = self.expand_medical_abbreviations(lowered)

        sentences = self.sentence_tokenize(expanded)
        tokens = self.word_tokenize(expanded)
        tokens_no_punct = self.word_tokenize_no_punct(expanded)

        return {
            "original_text": text,
            "cleaned_text": cleaned,
            "lowercased_text": lowered,
            "normalized_text": expanded,
            "sentences": sentences,
            "tokens": tokens,
            "tokens_no_punct": tokens_no_punct,
        }