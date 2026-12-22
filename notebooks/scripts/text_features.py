"""
Regex features pulled from free text (description, title).
Patterns first written in 09_description, moved here so later notebooks can import them.
"""
import re

import pandas as pd

layout_patterns = {
    "open_kitchen": r"\b(?<!semi )(?<!semi-)open[- ]*(?:plan\s+)?(?:\w+\s+){0,2}kitchen\b",
    "closed_kitchen": r"\bclose[d]?[- ]*(?:plan\s+)?(?:\w+\s+){0,2}kitchen\b",
    "semi_open_kitchen": r"\bsemi[- ]*open[- ]*(?:plan\s+)?kitchen\b",
    "maid_room": r"\bmaid(?:s|['’]s)?\s*(?:room|quarters)\b",
    "laundry_room": r"\blaundry(?:\s+(?:room|area))?\b",
    "storage_room": r"\b(?:storage|store\s*room)\b",
    "guest_toilet": r"\bguest\s+(?:toilet|bathroom|washroom|wc)\b",
    "en_suite": r"\ben[- ]*suite\b",
}

outdoor_patterns = {
    "sea_view": r"\bsea\s*views?\b",
    "city_view": r"\bcity\s*views?\b",
    "water_view": r"\b(?:water|waterfront|ocean)\s*views?\b",
    "lagoon_view": r"\blagoon\s*views?\b",
    "marina_view": r"\bmarina\s*views?\b",
    "garden_view": r"\bgarden\s*views?\b",
    "private_garden": r"\bprivate\s+garden\b",
    "private_pool": r"\bprivate\s+(?:swimming\s+)?pool\b",
    "shared_pool": r"\b(?:shared|communal|common)\s+(?:swimming\s+)?pool\b",
    "beach_access": r"\bbeach\s+access\b",
}

service_patterns = {
    "central_ac": r"\bcentral(?:ized|ised)?[- ]+(?:ac|air conditioning|cooling)\b",
    "split_ac": r"\bsplit\s+(?:ac|air conditioning)\b",
    "internet": r"\b(?:internet|wi[- ]?fi)\b",
    "housekeeping": r"\b(?:house\s*keeping|cleaning\s+service)\b",
    "maintenance": r"\bmaintenance\b",
    "municipality_tax": r"\bmunicipality\s+tax\b",
    "ewa_unlimited": r"\b(?:unlimited\s+ewa|ewa\s*(?:is|with|:)?\s*unlimited)\b",
    "ewa_limit": r"\b(?:ewa\s+(?:cap|limit|with\s+(?:a\s+)?limit)|(?:capped|limited)\s+ewa)\b",
}

property_patterns = {
    "brand_new": r"\bbrand[- ]*new\b",
    "renovated": r"\brenovat(?:ed|ion)\b",
    "compound": r"\bcompound\b",
    "navy_approved": r"\bnavy[- ]*approved\b",
    "high_floor": r"\b(?:high|higher|top)\s+floor\b",
    "duplex": r"\bduplex\b",
    "penthouse": r"\bpenthouse\b",
}

marketing_patterns = {
    "luxury": r"\b(?:luxur(?:y|ious)|lavish|elegant|prestigious|high[- ]end)\b",
    "spacious": r"\b(?:spacious|huge|large|big)\b",
    "modern": r"\b(?:modern|contemporary|stylish)\b",
    "budget": r"\b(?:budget|affordable|cheap|low\s+(?:price|rent))\b",
    "family": r"\bfamil(?:y|ies)\b",
    "all_inclusive": r"\b(?:all[- ]*inclusive|inclusive)\b",
    "beachfront": r"\bbeach\s*front\b",
    "studio": r"\bstudio\b",
    "furnished": r"\b(?<!un)(?<!un-)(?<!semi )(?<!semi-)(?:fully\s+)?furnished\b",
    "semi_furnished": r"\b(?:semi|partly|partially)[- ]*furnished\b",
    "unfurnished": r"\bun[- ]*furnished\b",
}

flag_patterns = {
    **layout_patterns,
    **outdoor_patterns,
    **service_patterns,
    **property_patterns,
    **marketing_patterns,
}

number = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten"

numeric_patterns = {
    "bedrooms": rf"\b({number})\s*[- ]?\s*(?:\w+\s+){{0,2}}(?:bedrooms?|br\b|bhk\b)",
    "bathrooms": rf"\b({number})\s*[- ]?\s*(?:\w+\s+){{0,2}}(?:bathrooms?|toilets?)",
    "size": r"\b(\d+(?:\.\d+)?)\s*(?:sqm|sq\.?\s*m\b|square\s+met(?:er|re)s?|m²|m2)",
    "parking_count": r"\b(\d+)\s+(?:car\s+)?park(?:ing|s)?\b",
    # whole buildings / bulk units: "80 APARTMENTS", "18 Modern Furnished Flats", "171 Rooms"
    "units": r"\b(\d+)\s*(?:\w+\s+){0,2}(?:apartments|flats|units|rooms|studios)\b",
}

word_to_num = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

# anything outside these ranges is a phone number, price, etc., not the feature
plausible = {
    "bedrooms": (0, 15),
    "bathrooms": (1, 15),
    "size": (15, 5000),
    "parking_count": (1, 10),
    "units": (2, 500),
}


def extract_flags(text, prefix, patterns=flag_patterns) -> pd.DataFrame:
    """
    One 0/1 column per pattern: does the text mention it?
    """
    flags = pd.DataFrame(index=text.index)

    for feature, pattern in patterns.items():
        flags[f"{prefix}_{feature}"] = text.str.contains(
            pattern,
            case=False,
            na=False
        ).astype("int8")

    return flags


def extract_numbers(text, prefix, patterns=numeric_patterns) -> pd.DataFrame:
    """
    Pulls the first number matched by each numeric pattern, NaN if missing or implausible.
    """
    numbers = pd.DataFrame(index=text.index)

    for feature, pattern in patterns.items():
        found = (
            text.str.extract(pattern, flags=re.IGNORECASE)[0]
            .str.lower()
            .replace(word_to_num)
        )
        found = pd.to_numeric(found, errors="coerce")

        low, high = plausible[feature]
        numbers[f"{prefix}_{feature}"] = found.where(found.between(low, high))

    return numbers


def text_features(df, columns=("description", "title")) -> pd.DataFrame:
    """
    Flags + numbers for every text column, prefixed by a short name (desc_, title_).
    """
    prefixes = {"description": "desc", "title": "title"}

    return pd.concat(
        [
            frame
            for col in columns
            for frame in (
                extract_flags(df[col], prefixes.get(col, col)),
                extract_numbers(df[col], prefixes.get(col, col)),
            )
        ],
        axis=1
    )
