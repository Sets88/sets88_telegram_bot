"""Languages the Greek app can work with"""


# Telegram language_code -> (human-readable name, writing system)
LANGUAGES: dict[str, tuple[str, str]] = {
    'ru': ('Russian', 'cyrillic'),
    'uk': ('Ukrainian', 'cyrillic'),
    'be': ('Belarusian', 'cyrillic'),
    'bg': ('Bulgarian', 'cyrillic'),
    'sr': ('Serbian', 'cyrillic'),
    'el': ('Greek', 'greek'),
    'en': ('English', 'latin'),
    'de': ('German', 'latin'),
    'fr': ('French', 'latin'),
    'es': ('Spanish', 'latin'),
    'it': ('Italian', 'latin'),
    'pt': ('Portuguese', 'latin'),
    'pl': ('Polish', 'latin'),
    'tr': ('Turkish', 'latin'),
}

# Languages Greek can be learned from
STUDY_LANGUAGES = {code: name for code, (name, _) in LANGUAGES.items() if code != 'el'}
