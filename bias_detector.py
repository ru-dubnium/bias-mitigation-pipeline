"""
Bias Detection Model — Classifies job descriptions as biased or neutral.
Supports three training modes:
  1. Baseline (standard classifier)
  2. CDA (Counterfactual Data Augmented training)
  3. Adversarial Debiasing (adversarial network penalizes bias-correlated features)
"""
import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import pickle


class BiasDetector:
    """
    NLP classifier that detects bias in job descriptions.
    Uses TF-IDF features + Logistic Regression.
    """
    
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.classifier = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.is_trained = False
        self.training_mode = "baseline"
    
    def train(self, texts, labels, mode="baseline"):
        """
        Train the bias detection model.
        
        Args:
            texts: List of job description strings
            labels: List of 0 (neutral) or 1 (biased) labels
            mode: "baseline", "cda", or "adversarial"
        """
        self.training_mode = mode
        
        # Vectorize
        X = self.vectorizer.fit_transform(texts)
        y = np.array(labels)
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train classifier
        self.classifier.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.classifier.predict(X_test)
        
        results = {
            "mode": mode,
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred, average="weighted"),
            "report": classification_report(y_test, y_pred, target_names=["Neutral", "Biased"], output_dict=True),
            "n_train": X_train.shape[0],
            "n_test": X_test.shape[0],
        }
        
        print(f"\n{'='*60}")
        print(f"Training Results ({mode.upper()} mode)")
        print(f"{'='*60}")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"F1 Score: {results['f1_score']:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Neutral", "Biased"]))
        
        return results
    
    def predict(self, text):
        """
        Predict if a job description is biased.
        
        Args:
            text: Single job description string
        Returns:
            dict with prediction, confidence, and bias indicators
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        
        X = self.vectorizer.transform([text])
        prediction = self.classifier.predict(X)[0]
        probabilities = self.classifier.predict_proba(X)[0]
        
        # Get top contributing features (bias indicators)
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.classifier.coef_[0]
        
        # Get the TF-IDF values for this text
        tfidf_values = X.toarray()[0]
        
        # Feature importance = coefficient * tfidf value
        feature_importance = coefficients * tfidf_values
        
        # Get top bias indicators (positive = biased, negative = neutral)
        top_indices = np.argsort(feature_importance)
        top_bias_indicators = []
        for idx in top_indices[-10:]:
            if tfidf_values[idx] > 0:
                top_bias_indicators.append({
                    "term": feature_names[idx],
                    "importance": float(feature_importance[idx]),
                })
        top_bias_indicators.reverse()
        
        return {
            "is_biased": bool(prediction == 1),
            "confidence": float(max(probabilities)),
            "bias_probability": float(probabilities[1]),
            "neutral_probability": float(probabilities[0]),
            "bias_indicators": top_bias_indicators,
            "model_mode": self.training_mode,
        }
    
    def get_bias_score(self, text):
        """Return a 0-100 bias score for a text."""
        result = self.predict(text)
        return round(result["bias_probability"] * 100, 1)
    
    def save(self, path):
        """Save model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "classifier": self.classifier,
                "training_mode": self.training_mode,
                "is_trained": self.is_trained,
            }, f)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.classifier = data["classifier"]
        self.training_mode = data["training_mode"]
        self.is_trained = data["is_trained"]
        print(f"Model loaded from {path} (mode: {self.training_mode})")


# ============================================================================
# ADVERSARIAL DEBIASING
# ============================================================================

class AdversarialBiasDetector:
    """
    Adversarial Debiasing approach:
    
    Architecture:
      Input → [Feature Extractor] → features → [Bias Classifier] → bias prediction
                                       ↓
                                   [Adversary] → demographic prediction (to be fooled)
    
    The adversary tries to predict the demographic direction (masculine/feminine)
    from the features. The main model is penalized if the adversary succeeds,
    forcing the feature extractor to learn demographic-invariant representations.
    
    This is a simplified sklearn-based implementation. For production, 
    use PyTorch with GradientReversal layers.
    """
    
    def __init__(self, max_features=5000, adversary_weight=1.0):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.main_classifier = LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=42
        )
        self.adversary = LogisticRegression(
            C=1.0, max_iter=500, random_state=42
        )
        self.adversary_weight = adversary_weight
        self.is_trained = False
        self.training_mode = "adversarial"
    
    def train(self, texts, labels, demographic_labels):
        """
        Train with adversarial debiasing.
        
        Phase 1: Train main classifier on bias detection
        Phase 2: Train adversary to predict demographics from features
        Phase 3: Retrain main classifier with adversarial regularization
                 (removing features the adversary relies on most)
        
        Args:
            texts: List of job description strings
            labels: Bias labels (0/1)
            demographic_labels: Direction labels (0=masculine, 1=feminine, 2=neutral)
        """
        X = self.vectorizer.fit_transform(texts)
        y_bias = np.array(labels)
        y_demo = np.array(demographic_labels)
        
        X_train, X_test, y_train, y_test, d_train, d_test = train_test_split(
            X, y_bias, y_demo, test_size=0.2, random_state=42, stratify=y_bias
        )
        
        # Phase 1: Train main classifier
        print("\n[Phase 1] Training main bias classifier...")
        self.main_classifier.fit(X_train, y_train)
        y_pred_phase1 = self.main_classifier.predict(X_test)
        acc_phase1 = accuracy_score(y_test, y_pred_phase1)
        print(f"  Phase 1 Accuracy: {acc_phase1:.4f}")
        
        # Phase 2: Train adversary to predict demographics
        print("[Phase 2] Training adversary (demographic predictor)...")
        # Filter for only biased samples (demographics are meaningful there)
        biased_mask_train = y_train == 1
        if biased_mask_train.sum() > 10:
            self.adversary.fit(X_train[biased_mask_train], d_train[biased_mask_train])
            biased_mask_test = y_test == 1
            if biased_mask_test.sum() > 5:
                d_pred = self.adversary.predict(X_test[biased_mask_test])
                adv_acc = accuracy_score(d_test[biased_mask_test], d_pred)
                print(f"  Adversary accuracy (demographic prediction): {adv_acc:.4f}")
                print(f"  (Higher = model leaks demographic info → bad)")
        
        # Phase 3: Adversarial regularization
        # Identify features that the adversary relies on most (demographic-correlated)
        print("[Phase 3] Applying adversarial regularization...")
        if hasattr(self.adversary, 'coef_'):
            adv_coef = np.abs(self.adversary.coef_).mean(axis=0)
            # Zero out / reduce weight of features the adversary uses most
            # This is a feature-masking approximation of gradient reversal
            threshold = np.percentile(adv_coef, 100 - (self.adversary_weight * 10))
            demographic_features = adv_coef > threshold
            
            X_train_debiased = X_train.toarray()
            X_test_debiased = X_test.toarray()
            
            # Reduce (not eliminate) demographic features
            reduction_factor = 0.1
            X_train_debiased[:, demographic_features] *= reduction_factor
            X_test_debiased[:, demographic_features] *= reduction_factor
            
            # Retrain with debiased features
            self.main_classifier.fit(X_train_debiased, y_train)
            y_pred_phase3 = self.main_classifier.predict(X_test_debiased)
            acc_phase3 = accuracy_score(y_test, y_pred_phase3)
            f1_phase3 = f1_score(y_test, y_pred_phase3, average="weighted")
            
            # Check adversary accuracy on debiased features (should be lower)
            if biased_mask_test.sum() > 5:
                d_pred_debiased = self.adversary.predict(X_test_debiased[biased_mask_test])
                adv_acc_debiased = accuracy_score(d_test[biased_mask_test], d_pred_debiased)
                print(f"  Adversary accuracy after debiasing: {adv_acc_debiased:.4f}")
                print(f"  Demographic leakage reduced by: {(adv_acc - adv_acc_debiased) * 100:.1f}%")
            
            n_masked = demographic_features.sum()
            print(f"  Features masked/reduced: {n_masked}")
            print(f"  Phase 3 Accuracy: {acc_phase3:.4f}")
            print(f"  Phase 3 F1 Score: {f1_phase3:.4f}")
            
            self._demographic_features = demographic_features
            self._reduction_factor = reduction_factor
        
        self.is_trained = True
        
        print(f"\n{'='*60}")
        print(f"ADVERSARIAL DEBIASING COMPLETE")
        print(f"{'='*60}")
        print(classification_report(y_test, y_pred_phase3, target_names=["Neutral", "Biased"]))
        
        return {
            "mode": "adversarial",
            "accuracy_before": acc_phase1,
            "accuracy_after": acc_phase3,
            "f1_score": f1_phase3,
            "features_masked": int(n_masked) if hasattr(self, '_demographic_features') else 0,
        }
    
    def predict(self, text):
        """Predict with the debiased model."""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        
        X = self.vectorizer.transform([text]).toarray()
        
        # Apply same debiasing to input
        if hasattr(self, '_demographic_features'):
            X[:, self._demographic_features] *= self._reduction_factor
        
        prediction = self.main_classifier.predict(X)[0]
        probabilities = self.main_classifier.predict_proba(X)[0]
        
        return {
            "is_biased": bool(prediction == 1),
            "confidence": float(max(probabilities)),
            "bias_probability": float(probabilities[1]),
            "neutral_probability": float(probabilities[0]),
            "model_mode": "adversarial",
        }


# ============================================================================
# DEBIASED REWRITE SUGGESTIONS
# ============================================================================

from generate_dataset import NEUTRAL_REPLACEMENTS, GENDERED_BIAS_PAIRS, AGE_BIAS_TERMS, RACIAL_BIAS_TERMS

def suggest_debiased_rewrite(text):
    """
    Suggest a debiased version of a job description.
    Replaces biased terms with neutral alternatives.
    
    Returns:
        dict with original text, rewritten text, and list of changes made
    """
    changes = []
    rewritten = text
    
    # Apply neutral replacements
    for biased_term, neutral_term in NEUTRAL_REPLACEMENTS.items():
        pattern = re.compile(re.escape(biased_term), re.IGNORECASE)
        if pattern.search(rewritten):
            rewritten = pattern.sub(neutral_term, rewritten)
            if neutral_term:
                changes.append(f"'{biased_term}' → '{neutral_term}'")
            else:
                changes.append(f"Removed '{biased_term}'")
    
    # Flag remaining biased terms that don't have direct replacements
    all_biased_terms = (
        GENDERED_BIAS_PAIRS["masculine"][:15] +
        GENDERED_BIAS_PAIRS["feminine"][:15] +
        AGE_BIAS_TERMS["young_biased"] +
        AGE_BIAS_TERMS["old_biased"]
    )
    
    flagged = []
    for term in all_biased_terms:
        if term.lower() in rewritten.lower() and term.lower() not in [c.split("→")[0].strip().strip("'") for c in changes]:
            flagged.append(term)
    
    return {
        "original": text,
        "rewritten": rewritten,
        "changes": changes,
        "remaining_flags": flagged,
        "n_changes": len(changes),
    }
