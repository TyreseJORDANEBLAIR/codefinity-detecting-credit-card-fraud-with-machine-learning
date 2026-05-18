import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, auc
)
import matplotlib.pyplot as plt

# Load and preprocess data
df = pd.read_csv("creditcard.csv")
data_filtered = df.drop(['Time'], axis=1)
scaler = StandardScaler()
data_filtered['Amount'] = scaler.fit_transform(data_filtered[['Amount']])

X = data_filtered.drop('Class', axis=1)
y = data_filtered['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# --- Use class weighting to penalize misclassification of fraud more ---
model_weighted = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)
model_weighted.fit(X_train, y_train)
y_scores = model_weighted.predict_proba(X_test)[:, 1]

# --- Choose a custom threshold based on precision-recall tradeoff ---
precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores)
pr_auc = auc(recalls, precisions)

# Print AUC-PR
print(f"Precision-Recall AUC: {pr_auc:.4f}")

# Plot precision vs. recall to pick threshold
plt.figure(figsize=(6, 4))
plt.plot(thresholds, precisions[:-1], label='Precision')
plt.plot(thresholds, recalls[:-1], label='Recall')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision and Recall vs. Threshold')
plt.legend()
plt.tight_layout()
plt.show()

# Select threshold where recall is high (e.g., >= 0.90)
best_idx = next(i for i, r in enumerate(recalls) if r >= 0.90)
best_threshold = thresholds[best_idx]
print(f"Selected threshold for Recall >= 0.90: {best_threshold:.4f}")

# Apply threshold to get final predictions
y_pred_custom = (y_scores >= best_threshold).astype(int)
cm_custom = confusion_matrix(y_test, y_pred_custom)
tn, fp, fn, tp = cm_custom.ravel()

print("\n=== Custom-Threshold Model ===")
print("Confusion Matrix:")
print(cm_custom)
print(f"False Positives: {fp}, False Negatives: {fn}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_custom, digits=4))