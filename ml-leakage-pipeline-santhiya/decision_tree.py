from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Create dataset
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Step 2: Split dataset (THIS WAS MISSING ❗)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Train models with different depths
depths = [1, 5, 20]

for depth in depths:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    print(f"Depth {depth}: Train={train_acc:.3f}, Test={test_acc:.3f}")