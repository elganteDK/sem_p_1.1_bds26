from __future__ import annotations

# Standard Danish stop-words (preserving domain-relevant words and avoiding 'ai'/'ml'/'data')
DANISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "ad", "af", "al", "aldrig", "alle", "alt", "altid", "anden", "andet", "andre",
        "at", "bag", "bare", "begge", "blandt", "blev", "blive", "bliver", "burde", "både",
        "bør", "da", "de", "dem", "den", "denne", "der", "derefter", "deres", "derfor",
        "dermed", "derpå", "des", "det", "dette", "dig", "din", "dine", "disse", "dit",
        "dog", "du", "efter", "egen", "egne", "ej", "eller", "ellers", "en", "end",
        "endnu", "ene", "eneste", "enhver", "er", "et", "få", "får", "fået", "flere",
        "fleste", "for", "fordi", "forrige", "fra", "før", "først", "første", "gennem",
        "gik", "giv", "give", "giver", "gjorde", "god", "godt", "gå", "går", "gør", "gøre",
        "ham", "han", "hans", "har", "havde", "have", "helt", "hen", "hende", "hendes",
        "her", "hos", "hun", "hvad", "hvem", "hver", "hvilke", "hvilken", "hvilket",
        "hvis", "hvor", "hvordan", "hvorefter", "hvorfor", "hvorfra", "hvornår", "i",
        "igen", "ikke", "imellem", "imod", "ind", "inden", "ingen", "intet", "ja", "jeg",
        "jer", "jeres", "jo", "kan", "kom", "komme", "kommer", "kun", "kunne", "lad",
        "lang", "langs", "lav", "lide", "lige", "lille", "længe", "man", "mange", "med", "meget",
        "mellem", "men", "mens", "mere", "mest", "mig", "min", "mindre", "mindst", "mine",
        "mit", "mod", "må", "måde", "måske", "ned", "nej", "nemlig", "noget", "nogle",
        "nogen", "nok", "nu", "ny", "nye", "nyt", "når", "nær", "næste", "næsten", "og",
        "også", "om", "omkring", "op", "os", "over", "overalt", "på", "ret", "rigtig",
        "samme", "sammen", "samt", "se", "selv", "selvom", "senere", "ser", "siden",
        "sig", "siger", "sin", "sine", "sit", "skal", "skulle", "slet", "som", "stor",
        "store", "stort", "stå", "står", "synes", "så", "sådan", "således", "tag", "tage",
        "temmelig", "thi", "tid", "til", "tilbage", "to", "tog", "ud", "ude", "uden",
        "under", "var", "ved", "vi", "vil", "ville", "vist", "vores", "være", "været",
        "vær", "øvrigt",
    }
)

# Standard English stop-words (preserving domain-relevant terms like 'ai', 'not' optional? keep standard function words)
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
        "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
        "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
        "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
        "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
        "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
        "it's", "its", "itself", "just", "let's", "may", "me", "might", "more", "most",
        "must", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
        "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
        "same", "shall", "shan't", "she", "she'd", "she'll", "she's", "should",
        "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their",
        "theirs", "them", "themselves", "then", "there", "there's", "these", "they",
        "they'd", "they'll", "they're", "they've", "this", "those", "through", "to",
        "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll",
        "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
        "where's", "which", "while", "who", "who's", "whom", "why", "why's", "will",
        "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're",
        "you've", "your", "yours", "yourself", "yourselves",
    }
)


def get_stopwords_for_language(language: str | None) -> frozenset[str]:
    lang = (language or "").strip().lower()
    if lang == "da":
        return DANISH_STOPWORDS
    if lang == "en":
        return ENGLISH_STOPWORDS
    return frozenset()
