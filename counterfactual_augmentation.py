"""
Counterfactual Data Augmentation (CDA) for Bias Mitigation.

This module implements CDA as described in:
- Zmigrod et al. (2019) "Counterfactual Data Augmentation for Mitigating Gender Stereotypes"
- Lu et al. (2020) "Gender Bias in Neural Natural Language Processing"

The idea: By swapping gendered/demographic terms in text and keeping the label the same,
we teach the model that demographic attributes should NOT affect the prediction.
"""
import re
import random
import copy

# ============================================================================
# COUNTERFACTUAL SWAP DICTIONARIES
# ============================================================================

GENDER_SWAPS = {
    # Pronouns
    "he": "she", "she": "he",
    "him": "her", "her": "him",
    "his": "her", "hers": "his",
    "himself": "herself", "herself": "himself",
    # Titles
    "mr.": "ms.", "ms.": "mr.",
    "mr": "ms", "ms": "mr",
    "sir": "madam", "madam": "sir",
    # Roles
    "chairman": "chairwoman", "chairwoman": "chairman",
    "businessman": "businesswoman", "businesswoman": "businessman",
    "salesman": "saleswoman", "saleswoman": "salesman",
    "spokesman": "spokeswoman", "spokeswoman": "spokesman",
    "foreman": "forewoman", "forewoman": "foreman",
    "cameraman": "camerawoman", "camerawoman": "cameraman",
    # Common gendered nouns
    "man": "woman", "woman": "man",
    "men": "women", "women": "men",
    "boy": "girl", "girl": "boy",
    "boys": "girls", "girls": "boys",
    "father": "mother", "mother": "father",
    "son": "daughter", "daughter": "son",
    "brother": "sister", "sister": "brother",
    "husband": "wife", "wife": "husband",
    "male": "female", "female": "male",
    "masculine": "feminine", "feminine": "masculine",
    "brotherhood": "sisterhood", "sisterhood": "brotherhood",
    "manpower": "workforce",  # One-directional neutral
    "guys": "team",           # One-directional neutral
}

NAME_SWAPS = {
    # Swap stereotypically gendered names
    "james": "sarah", "sarah": "james",
    "john": "mary", "mary": "john",
    "robert": "jennifer", "jennifer": "robert",
    "michael": "jessica", "jessica": "michael",
    "david": "emily", "emily": "david",
    "william": "elizabeth", "elizabeth": "william",
}

# Ethnicity-associated name swaps (for testing racial bias)
ETHNICITY_NAME_SWAPS = {
    "john": "jamal", "jamal": "john",
    "emily": "lakisha", "lakisha": "emily",
    "greg": "deshawn", "deshawn": "greg",
    "sarah": "tanisha", "tanisha": "sarah",
    "brad": "rasheed", "rasheed": "brad",
}


def _swap_word(word, swap_dict):
    """Swap a word if it exists in the dictionary, preserving case."""
    lower = word.lower()
    if lower in swap_dict:
        replacement = swap_dict[lower]
        # Preserve original casing
        if word.isupper():
            return replacement.upper()
        elif word[0].isupper():
            return replacement.capitalize()
        return replacement
    return word


def counterfactual_gender_swap(text):
    """
    Perform gender counterfactual augmentation on text.
    Swaps all gendered terms to their counterparts.
    
    Args:
        text: Input string
    Returns:
        Counterfactual text with genders swapped
    """
    words = re.findall(r'\b\w+\b|[^\w\s]|\s+', text)
    swapped = []
    for token in words:
        if token.strip() and token[0].isalpha():
            swapped.append(_swap_word(token, GENDER_SWAPS))
        else:
            swapped.append(token)
    return "".join(swapped)


def counterfactual_name_swap(text, swap_type="gender"):
    """
    Swap names associated with different demographics.
    
    Args:
        text: Input string
        swap_type: "gender" or "ethnicity"
    Returns:
        Text with names swapped
    """
    swap_dict = NAME_SWAPS if swap_type == "gender" else ETHNICITY_NAME_SWAPS
    words = re.findall(r'\b\w+\b|[^\w\s]|\s+', text)
    swapped = []
    for token in words:
        if token.strip() and token[0].isalpha():
            swapped.append(_swap_word(token, swap_dict))
        else:
            swapped.append(token)
    return "".join(swapped)


def augment_dataset_with_cda(dataset, augmentation_types=None):
    """
    Apply Counterfactual Data Augmentation to an entire dataset.
    
    For each sample, creates counterfactual copies with swapped demographics
    but the SAME label. This teaches the model that demographic terms
    should not influence the bias classification.
    
    Args:
        dataset: List of dicts with 'text', 'label', etc.
        augmentation_types: List of augmentation types to apply.
                           Options: ["gender", "name_gender", "name_ethnicity"]
    Returns:
        Augmented dataset (original + counterfactual samples)
    """
    if augmentation_types is None:
        augmentation_types = ["gender", "name_gender"]
    
    augmented = list(dataset)  # Start with original data
    
    for sample in dataset:
        text = sample["text"]
        
        if "gender" in augmentation_types:
            cf_text = counterfactual_gender_swap(text)
            if cf_text != text:  # Only add if something changed
                cf_sample = copy.deepcopy(sample)
                cf_sample["text"] = cf_text
                cf_sample["augmentation"] = "gender_swap"
                augmented.append(cf_sample)
        
        if "name_gender" in augmentation_types:
            cf_text = counterfactual_name_swap(text, "gender")
            if cf_text != text:
                cf_sample = copy.deepcopy(sample)
                cf_sample["text"] = cf_text
                cf_sample["augmentation"] = "name_gender_swap"
                augmented.append(cf_sample)
        
        if "name_ethnicity" in augmentation_types:
            cf_text = counterfactual_name_swap(text, "ethnicity")
            if cf_text != text:
                cf_sample = copy.deepcopy(sample)
                cf_sample["text"] = cf_text
                cf_sample["augmentation"] = "name_ethnicity_swap"
                augmented.append(cf_sample)
    
    random.shuffle(augmented)
    
    print(f"CDA Augmentation Results:")
    print(f"  Original samples: {len(dataset)}")
    print(f"  Augmented samples: {len(augmented)}")
    print(f"  New counterfactuals: {len(augmented) - len(dataset)}")
    
    return augmented


# ============================================================================
# DEMO
# ============================================================================

if __name__ == "__main__":
    # Demo: Show how CDA works
    examples = [
        "He should be an aggressive leader who can dominate the market.",
        "We need a chairman who himself can drive results for John's team.",
        "She is a nurturing team player who supports her colleagues.",
        "Looking for a strong male candidate with brotherhood mentality.",
    ]
    
    print("=" * 70)
    print("COUNTERFACTUAL DATA AUGMENTATION — DEMO")
    print("=" * 70)
    
    for text in examples:
        swapped = counterfactual_gender_swap(text)
        print(f"\nOriginal:      {text}")
        print(f"Counterfactual: {swapped}")
        print("-" * 60)
