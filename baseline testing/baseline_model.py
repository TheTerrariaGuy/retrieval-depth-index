import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.datasets import fetch_20newsgroups
import nltk
from nltk.corpus import stopwords

# Download required NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

def balance_dataset_indices(labels, false_ratio=0.2):
    """Balance dataset to specified False ratio using the same method as train.py"""
    true_count = np.sum(labels == 1)
    false_count = np.sum(labels == 0)
    
    print(f"  Original distribution - True: {true_count}, False: {false_count}")
    
    if true_count == 0 or false_count == 0:
        print("  Warning: One class has 0 samples, skipping balancing")
        return np.arange(len(labels))
    
    true_ratio = 1.0 - false_ratio
    
    max_possible_false = int(true_count * false_ratio / true_ratio)
    max_possible_true = int(false_count * true_ratio / false_ratio)
    
    if max_possible_false <= false_count:
        target_false = max_possible_false
        target_true = true_count
    else:
        target_false = false_count
        target_true = max_possible_true
    
    true_indices = np.where(labels == 1)[0]
    false_indices = np.where(labels == 0)[0]
    
    np.random.seed(67)
    selected_true = np.random.choice(true_indices, min(target_true, len(true_indices)), replace=False)
    selected_false = np.random.choice(false_indices, min(target_false, len(false_indices)), replace=False)
    
    balanced_indices = np.concatenate([selected_true, selected_false])
    np.random.shuffle(balanced_indices)
    
    actual_false_ratio = target_false / (target_true + target_false)
    print(f"  New distribution - True: {target_true}, False: {target_false} (False ratio: {actual_false_ratio:.3f})")
    return balanced_indices

def split_like_train_py(data_size, seed=67):
    """Split data indices exactly like train.py: 80% train, 10% val, 10% test"""
    # First split: 80% train, 20% temp
    indices = np.arange(data_size)
    train_indices, temp_indices = train_test_split(
        indices, test_size=0.2, random_state=seed
    )
    
    # Second split: split the 20% into 10% val, 10% test
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=0.5, random_state=seed
    )
    
    return train_indices, val_indices, test_indices

# Load and prepare corpus for IDF calculation
print("Loading corpus for IDF calculation...")
corpus = fetch_20newsgroups(subset='train').data
vec = TfidfVectorizer(use_idf=True, smooth_idf=True, norm=None) 
X = vec.fit_transform(corpus)
idf_by_term = dict(zip(vec.get_feature_names_out(), vec.idf_))
print(f"Loaded corpus with {len(corpus)} documents and {len(idf_by_term)} terms")

# Feature extraction functions
def query_length(q): 
    return len(q.split())

def average_idf(q):
    toks = [t.lower() for t in q.split()]
    vals = [idf_by_term.get(t, 0.0) for t in toks]
    return float(np.mean(vals)) if vals else 0.0

def stopword_ratio(query):
    tokens = nltk.word_tokenize(query)
    if not tokens:
        return 0.0
    stopword_count = sum(1 for t in tokens if t.lower() in stopwords.words('english'))
    return stopword_count / len(tokens)

def extract_features(prompt):
    """Extract all features for a single prompt"""
    return [
        query_length(prompt),
        average_idf(prompt), 
        stopword_ratio(prompt)
    ]

# Load training data (fv1.csv)
print("Loading training data (fv1.csv)...")
df_fv1 = pd.read_csv('../fv1.csv')
print(f"Loaded {len(df_fv1)} samples from fv1.csv")
print(f"FV1 Target distribution:\n{df_fv1['can_answer'].value_counts()}")

# Convert boolean labels to integers
y_fv1 = df_fv1['can_answer'].astype(int).values

# Split fv1 dataset 80:20 for training
print("\nSplitting fv1 dataset 80:20...")
train_indices, test_indices = train_test_split(
    np.arange(len(df_fv1)), test_size=0.2, random_state=67, stratify=y_fv1
)

df_train_raw = df_fv1.iloc[train_indices].reset_index(drop=True)
y_train_raw = y_fv1[train_indices]

print(f"Train size: {len(train_indices)} ({len(train_indices)/len(df_fv1)*100:.1f}%)")
print(f"Raw train distribution: {np.bincount(y_train_raw)}")

# Balance training set to 0.2 false ratio
print("\nBalancing training set to 0.2 false ratio...")
train_balanced_indices = balance_dataset_indices(y_train_raw, false_ratio=0.2)
df_train = df_train_raw.iloc[train_balanced_indices].reset_index(drop=True)
y_train = y_train_raw[train_balanced_indices]

print(f"Final training size: {len(df_train)} samples")
print(f"Final training distribution: {np.bincount(y_train)}")

# Load test data (test_data.csv)
print("\nLoading test data (test_data.csv)...")
df_test = pd.read_csv('../test_data.csv')
y_test = df_test['can_answer'].astype(int).values

print(f"Test size: {len(df_test)} samples")
print(f"Test distribution: {np.bincount(y_test)}")

# Extract features for training and test sets
print("\nExtracting features for training set...")
X_train = []
for i, prompt in enumerate(df_train['prompt']):
    if i % 1000 == 0:
        print(f"Processing training sample {i}/{len(df_train)}")
    X_train.append(extract_features(prompt))

print("\nExtracting features for test set...")
X_test = []
for i, prompt in enumerate(df_test['prompt']):
    if i % 1000 == 0:
        print(f"Processing test sample {i}/{len(df_test)}")
    X_test.append(extract_features(prompt))

X_train = np.array(X_train)
X_test = np.array(X_test)

feature_names = ['query_length', 'average_idf', 'stopword_ratio']
print(f"\nTraining feature matrix shape: {X_train.shape}")
print(f"Test feature matrix shape: {X_test.shape}")

print(f"\nTraining set feature statistics:")
train_feature_df = pd.DataFrame(X_train, columns=feature_names)
print(train_feature_df.describe())

# Train logistic regression model
print("\nTraining logistic regression model...")
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Evaluate model
print("\n" + "="*50)
print("MODEL EVALUATION RESULTS")
print("="*50)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
print("\nFeature Coefficients:")
for i, feature_name in enumerate(feature_names):
    coef = model.coef_[0][i]
    print(f"{feature_name}: {coef:.4f}")

print(f"\nIntercept: {model.intercept_[0]:.4f}")

# Save model results
results_df = pd.DataFrame({
    'feature': feature_names + ['intercept'],
    'coefficient': list(model.coef_[0]) + [model.intercept_[0]]
})

results_df.to_csv('baseline_model_coefficients.csv', index=False)
print("\nModel coefficients saved to 'baseline_model_coefficients.csv'")

# Save predictions for analysis
predictions_df = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred,
    'probability': y_pred_proba
})
predictions_df.to_csv('baseline_model_predictions.csv', index=False)
print("Predictions saved to 'baseline_model_predictions.csv'")