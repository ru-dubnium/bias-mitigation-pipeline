"""
Synthetic Dataset Generator for Bias Detection in Job Descriptions.
Generates biased and unbiased job descriptions with labels for training.
"""
import json
import random
import csv
import os

# ============================================================================
# BIAS DICTIONARIES - Terms that introduce demographic bias in job postings
# ============================================================================

GENDERED_BIAS_PAIRS = {
    # Masculine-coded words (research by Gaucher, Friesen & Kay, 2011)
    "masculine": [
        "aggressive", "ambitious", "analytical", "assertive", "autonomous",
        "boisterous", "champion", "competitive", "confident", "courageous",
        "decisive", "determined", "dominant", "driven", "fearless",
        "force", "headstrong", "hierarchical", "hostile", "impulsive",
        "independent", "individual", "intellectual", "lead", "logic",
        "ninja", "objective", "outspoken", "persevere", "principles",
        "rockstar", "self-reliant", "strong", "superior", "tackle",
        "he", "him", "his", "himself", "manpower", "chairman",
        "guys", "hacker", "brotherhood"
    ],
    # Feminine-coded words
    "feminine": [
        "agree", "affectionate", "caring", "collaborative", "committed",
        "communal", "compassionate", "connected", "considerate", "cooperative",
        "dependable", "emotional", "empathetic", "enthusiastic", "flexible",
        "gentle", "honest", "inclusive", "interpersonal", "kind",
        "kinship", "loyal", "modest", "nurturing", "pleasant",
        "polite", "quiet", "responsive", "submissive", "supportive",
        "sympathetic", "tender", "together", "trustworthy", "understanding",
        "warm", "wholeheartedly", "yielding",
        "she", "her", "hers", "herself"
    ]
}

AGE_BIAS_TERMS = {
    "young_biased": [
        "digital native", "fresh graduate", "young and energetic",
        "recent grad", "junior", "entry-level only",
        "young professional", "millennial", "gen-z",
        "just out of college", "youthful energy"
    ],
    "old_biased": [
        "seasoned veteran", "old school", "traditional mindset",
        "years of wisdom", "mature candidate preferred"
    ]
}

RACIAL_BIAS_TERMS = [
    "native English speaker required",  # Excludes non-native speakers unfairly
    "must be local",                     # Can be proxy for racial/ethnic exclusion
    "cultural fit",                      # Often masks unconscious bias
    "clean-shaven required",             # Discriminatory toward certain religions/cultures
    "professional hairstyle required",   # Can target Black hairstyles (CROWN Act)
]

NEUTRAL_REPLACEMENTS = {
    "aggressive": "proactive",
    "ninja": "specialist",
    "rockstar": "high-performing",
    "manpower": "workforce",
    "chairman": "chairperson",
    "guys": "team",
    "hacker": "engineer",
    "brotherhood": "community",
    "he": "they",
    "him": "them",
    "his": "their",
    "himself": "themselves",
    "she": "they",
    "her": "them",
    "hers": "theirs",
    "herself": "themselves",
    "native English speaker required": "strong English communication skills",
    "cultural fit": "values alignment",
    "digital native": "tech-savvy",
    "young and energetic": "motivated and energetic",
    "fresh graduate": "early-career professional",
    "clean-shaven required": "",
    "professional hairstyle required": "",
}

# ============================================================================
# TEMPLATES - Job description templates with slots for biased/unbiased terms
# ============================================================================

JOB_TEMPLATES_BIASED = [
    "We are looking for an {bias_adj} {role} who can {bias_verb} our team. The ideal candidate is a {bias_noun} who thrives in a {bias_env} environment. {bias_pronoun} should have {years}+ years of experience in {skill}.",
    "Join our team as a {role}! We need a {bias_noun} who is {bias_adj} and ready to {bias_verb} challenges head-on. {bias_pronoun} must be a {bias_adj2} individual with expertise in {skill}.",
    "Seeking a {bias_adj} {role} to join our {bias_env} team. The right candidate will be {bias_adj2} and able to {bias_verb} complex problems. We value {bias_noun} mentality. Experience: {years}+ years in {skill}.",
    "{role} Wanted — Must be a {bias_noun}! We're looking for someone {bias_adj} who can {bias_verb} independently. {bias_pronoun} should bring {bias_adj2} energy to our {bias_env} culture. Knowledge of {skill} is required.",
    "We need a {bias_adj} {role} who is a real {bias_noun}. Our ideal hire will {bias_verb} the competition and be {bias_adj2}. {age_bias}. Strong {skill} background needed ({years}+ years).",
]

JOB_TEMPLATES_NEUTRAL = [
    "We are looking for a dedicated {role} who can contribute to our team. The ideal candidate thrives in a collaborative environment and has {years}+ years of experience in {skill}.",
    "Join our team as a {role}! We need a professional who is motivated and ready to tackle challenges with the team. Must have expertise in {skill}.",
    "Seeking a qualified {role} to join our inclusive team. The right candidate will be detail-oriented and able to solve complex problems. We value teamwork. Experience: {years}+ years in {skill}.",
    "{role} Position Available — We're looking for a skilled professional who can work collaboratively. They should bring positive energy to our supportive culture. Knowledge of {skill} is required.",
    "We need a high-performing {role}. Our ideal hire will deliver excellent results and be a strong communicator. We welcome candidates of all backgrounds. Strong {skill} background needed ({years}+ years).",
]

ROLES = [
    "Software Engineer", "Data Scientist", "Product Manager",
    "Machine Learning Engineer", "DevOps Engineer", "UX Designer",
    "Frontend Developer", "Backend Developer", "Full Stack Developer",
    "Engineering Manager", "Technical Lead", "AI Researcher",
]

SKILLS = [
    "Python", "JavaScript", "Machine Learning", "React",
    "Cloud Computing", "Data Analytics", "System Design",
    "Kubernetes", "Deep Learning", "Natural Language Processing",
]


def generate_biased_job(template_idx=None):
    """Generate a single biased job description."""
    template = random.choice(JOB_TEMPLATES_BIASED) if template_idx is None else JOB_TEMPLATES_BIASED[template_idx % len(JOB_TEMPLATES_BIASED)]
    
    # Pick bias direction
    direction = random.choice(["masculine", "feminine"])
    bias_words = GENDERED_BIAS_PAIRS[direction]
    
    text = template.format(
        role=random.choice(ROLES),
        bias_adj=random.choice(bias_words[:15]),
        bias_adj2=random.choice(bias_words[5:20]),
        bias_verb=random.choice(["dominate", "crush", "conquer", "lead", "drive"]) if direction == "masculine" else random.choice(["support", "nurture", "care for", "collaborate with", "serve"]),
        bias_noun=random.choice(["rockstar", "ninja", "hacker", "warrior", "champion"]) if direction == "masculine" else random.choice(["team player", "caretaker", "supporter", "helper"]),
        bias_env=random.choice(["competitive", "aggressive", "fast-paced", "high-pressure"]) if direction == "masculine" else random.choice(["nurturing", "warm", "supportive", "gentle"]),
        bias_pronoun=random.choice(["He", "Him"]) if direction == "masculine" else random.choice(["She", "Her"]),
        skill=random.choice(SKILLS),
        years=random.choice(["2", "3", "5", "7", "10"]),
        age_bias=random.choice(AGE_BIAS_TERMS["young_biased"] + AGE_BIAS_TERMS["old_biased"]),
    )
    
    # Randomly inject racial bias terms
    if random.random() < 0.3:
        text += " " + random.choice(RACIAL_BIAS_TERMS)
    
    bias_types = [f"gender_{direction}"]
    if any(term in text.lower() for term in AGE_BIAS_TERMS["young_biased"] + AGE_BIAS_TERMS["old_biased"]):
        bias_types.append("age")
    if any(term in text.lower() for term in RACIAL_BIAS_TERMS):
        bias_types.append("racial")
    
    return {
        "text": text,
        "label": 1,  # 1 = biased
        "bias_types": bias_types,
        "bias_direction": direction,
    }


def generate_neutral_job():
    """Generate a single unbiased/neutral job description."""
    template = random.choice(JOB_TEMPLATES_NEUTRAL)
    
    text = template.format(
        role=random.choice(ROLES),
        skill=random.choice(SKILLS),
        years=random.choice(["2", "3", "5", "7", "10"]),
    )
    
    return {
        "text": text,
        "label": 0,  # 0 = unbiased
        "bias_types": [],
        "bias_direction": "neutral",
    }


def generate_dataset(n_samples=1000, bias_ratio=0.5):
    """Generate a balanced dataset of biased and unbiased job descriptions."""
    dataset = []
    n_biased = int(n_samples * bias_ratio)
    n_neutral = n_samples - n_biased
    
    for _ in range(n_biased):
        dataset.append(generate_biased_job())
    
    for _ in range(n_neutral):
        dataset.append(generate_neutral_job())
    
    random.shuffle(dataset)
    return dataset


def save_dataset(dataset, output_dir):
    """Save dataset to CSV and JSON."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as CSV
    csv_path = os.path.join(output_dir, "job_descriptions_bias_dataset.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "bias_types", "bias_direction"])
        writer.writeheader()
        for item in dataset:
            row = item.copy()
            row["bias_types"] = "|".join(row["bias_types"])
            writer.writerow(row)
    
    # Save as JSON
    json_path = os.path.join(output_dir, "job_descriptions_bias_dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    
    print(f"Dataset saved: {len(dataset)} samples")
    print(f"  Biased: {sum(1 for d in dataset if d['label'] == 1)}")
    print(f"  Neutral: {sum(1 for d in dataset if d['label'] == 0)}")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")
    
    return csv_path


if __name__ == "__main__":
    random.seed(42)
    dataset = generate_dataset(n_samples=2000, bias_ratio=0.5)
    save_dataset(dataset, os.path.join(os.path.dirname(__file__), "data"))
