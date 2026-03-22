"""
Training Pipeline — Trains and compares all three approaches:
  1. Baseline (standard classifier)
  2. CDA (counterfactual data augmented)
  3. Adversarial Debiasing
"""
import os
import sys
import json

# Ensure imports work
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_dataset, save_dataset
from counterfactual_augmentation import augment_dataset_with_cda
from bias_detector import BiasDetector, AdversarialBiasDetector


def run_training_pipeline():
    """Run the full training comparison pipeline."""
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "data")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    # ========================================
    # Step 1: Generate Dataset
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 1: GENERATING SYNTHETIC DATASET")
    print("=" * 70)
    
    dataset = generate_dataset(n_samples=2000, bias_ratio=0.5)
    save_dataset(dataset, data_dir)
    
    texts = [d["text"] for d in dataset]
    labels = [d["label"] for d in dataset]

    # ========================================
    # Step 2: Train Baseline Model
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 2: TRAINING BASELINE MODEL")
    print("=" * 70)
    
    baseline = BiasDetector(max_features=3000)
    baseline_results = baseline.train(texts, labels, mode="baseline")
    baseline.save(os.path.join(model_dir, "baseline_model.pkl"))

    # ========================================
    # Step 3: Apply CDA + Train
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 3: APPLYING COUNTERFACTUAL DATA AUGMENTATION")
    print("=" * 70)
    
    augmented_dataset = augment_dataset_with_cda(
        dataset,
        augmentation_types=["gender", "name_gender"]
    )
    
    aug_texts = [d["text"] for d in augmented_dataset]
    aug_labels = [d["label"] for d in augmented_dataset]
    
    cda_model = BiasDetector(max_features=3000)
    cda_results = cda_model.train(aug_texts, aug_labels, mode="cda")
    cda_model.save(os.path.join(model_dir, "cda_model.pkl"))

    # ========================================
    # Step 4: Adversarial Debiasing
    # ========================================
    print("\n" + "=" * 70)
    print("STEP 4: ADVERSARIAL DEBIASING")
    print("=" * 70)
    
    # Create demographic labels (0=masculine, 1=feminine, 2=neutral)
    demo_map = {"masculine": 0, "feminine": 1, "neutral": 2}
    demo_labels = [demo_map.get(d.get("bias_direction", "neutral"), 2) for d in dataset]
    
    adversarial = AdversarialBiasDetector(max_features=3000, adversary_weight=1.5)
    adv_results = adversarial.train(texts, labels, demo_labels)

    # ========================================
    # Step 5: Compare Results
    # ========================================
    print("\n" + "=" * 70)
    print("COMPARISON: BASELINE vs CDA vs ADVERSARIAL")
    print("=" * 70)
    
    comparison = {
        "Baseline": {
            "accuracy": baseline_results["accuracy"],
            "f1_score": baseline_results["f1_score"],
        },
        "CDA": {
            "accuracy": cda_results["accuracy"],
            "f1_score": cda_results["f1_score"],
        },
        "Adversarial": {
            "accuracy": adv_results.get("accuracy_after", 0),
            "f1_score": adv_results.get("f1_score", 0),
        },
    }
    
    print(f"\n{'Method':<20} {'Accuracy':<15} {'F1 Score':<15}")
    print("-" * 50)
    for method, metrics in comparison.items():
        print(f"{method:<20} {metrics['accuracy']:<15.4f} {metrics['f1_score']:<15.4f}")
    
    # Save comparison
    comparison_path = os.path.join(model_dir, "comparison_results.json")
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison saved to: {comparison_path}")

    # ========================================
    # Step 6: Demo Predictions
    # ========================================
    print("\n" + "=" * 70)
    print("DEMO: BIAS DETECTION ON SAMPLE TEXTS")
    print("=" * 70)
    
    test_texts = [
        "We need an aggressive rockstar engineer who can crush the competition. He should be a dominant leader.",
        "Looking for a nurturing caretaker who can support and serve our team. She should be warm and gentle.",
        "We're hiring a skilled ML Engineer who can collaborate with our inclusive team. 5+ years Python experience required.",
        "Seeking a young digital native who is a real ninja. Must be fresh out of college with hacker mentality.",
    ]
    
    for text in test_texts:
        result = baseline.predict(text)
        score = baseline.get_bias_score(text)
        label = "🔴 BIASED" if result["is_biased"] else "🟢 NEUTRAL"
        print(f"\n{label} (Score: {score}%)")
        print(f"  Text: {text[:80]}...")
        if result["bias_indicators"][:3]:
            top_terms = [ind["term"] for ind in result["bias_indicators"][:3]]
            print(f"  Top bias terms: {', '.join(top_terms)}")
    
    print("\n✅ Training pipeline complete!")
    print(f"   Models saved to: {model_dir}")
    return baseline, cda_model, comparison


if __name__ == "__main__":
    run_training_pipeline()
