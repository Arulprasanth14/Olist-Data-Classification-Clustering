import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv(
    r"olist_merged_dataset.csv",
    encoding='latin1',
    low_memory=False
)

# -------------------------------
# Preprocessing
# -------------------------------

missing_percentage = df.isnull().sum() * 100 / len(df)
missing_percentage = missing_percentage[missing_percentage > 0].sort_values()

plt.figure(figsize=(10, 8))
sns.barplot(x=missing_percentage, y=missing_percentage.index)
plt.title("Percentage of Missing Values per Column")
plt.xlabel("Percentage (%)")
plt.ylabel("Columns")
plt.show()

for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].fillna(df[col].median())
    elif df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])

for col in df.columns:
    if 'date' in col or 'dt' in col:
        df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)

df.dropna(subset=[col for col in df.columns if 'date' in col or 'dt' in col], inplace=True)

label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

print("✅ Preprocessing Done")

# -------------------------------
# Decision Tree Classifier
# -------------------------------
if "review_score" in df.columns:
    df["satisfied"] = (df["review_score"] >= 4).astype(int)
    df.columns = df.columns.astype(str)

    X = df.drop(columns=[col for col in df.columns if df[col].dtype == 'datetime64[ns]'])
    X = X.drop(["review_score", "satisfied"], axis=1, errors="ignore")
    y = df["satisfied"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dt_classifier = DecisionTreeClassifier(
        max_depth=4, random_state=42, class_weight="balanced"
    )
    dt_classifier.fit(X_train, y_train)

    y_pred = dt_classifier.predict(X_test)
    print("\n📌 Decision Tree Classification Report:")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(20, 10))
    plot_tree(
        dt_classifier,
        filled=True,
        feature_names=X.columns,
        class_names=["Not Satisfied", "Satisfied"],
        rounded=True,
        fontsize=8
    )
    plt.title("Decision Tree Visualization (Simplified, Max Depth 4)")
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["Not Satisfied", "Satisfied"], ax=ax)
    ax.set_title("Decision Tree Confusion Matrix")
    plt.show()

# -------------------------------
# Naïve Bayes Classifier
# -------------------------------
nb_classifier = GaussianNB()
nb_classifier.fit(X_train, y_train)
y_pred_nb = nb_classifier.predict(X_test)

print("\n📌 Naïve Bayes Classification Report:")
print(classification_report(y_test, y_pred_nb))

fig, ax = plt.subplots(figsize=(6, 6))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_nb, display_labels=["Not Satisfied", "Satisfied"], ax=ax)
ax.set_title("Naïve Bayes Confusion Matrix")
plt.show()

# -------------------------------
# Outlier Detection (IQR method)
# -------------------------------
cols_to_plot = ['price', 'payment_value', 'freight_value', 'product_photos_qty']
numeric_cols_subset = [col for col in cols_to_plot if col in df.columns]

if numeric_cols_subset:
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols_subset])
    scaled_df = pd.DataFrame(scaled_data, columns=numeric_cols_subset)

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=scaled_df, orient="h")
    plt.title("Boxplot of Key Numerical Features (Scaled)")
    plt.tight_layout()
    plt.show()

# -------------------------------
# Customer Segmentation (K-Means)
# -------------------------------
customer_df = df.copy()

if "payment_value" in customer_df.columns and "review_score" in customer_df.columns:
    features = customer_df[["payment_value", "review_score"]]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    customer_df["cluster"] = kmeans.fit_predict(scaled_features)

    print("\n📌 K-Means Customer Segments (Average values per cluster):")
    print(customer_df.groupby("cluster")[["payment_value", "review_score"]].mean())

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=customer_df["payment_value"],
        y=customer_df["review_score"],
        hue=customer_df["cluster"],
        palette="viridis",
        s=50,
        alpha=0.7
    )
    plt.title("Customer Segments: Payment Value vs. Review Score")
    plt.xlabel("Payment Value")
    plt.ylabel("Review Score")
    plt.tight_layout()
    plt.show()

# -------------------------------
# Apriori Association for Sparse OList Dataset
# -------------------------------
if "order_id" in df.columns and "product_id" in df.columns and "product_category_name" in df.columns:
    print("\n🔍 Running Apriori Association on multi-item orders...")

    # Only multi-item orders
    multi_item_orders = df.groupby("order_id")["product_id"].nunique()
    multi_orders = multi_item_orders[multi_item_orders > 1].index
    df_multi = df[df["order_id"].isin(multi_orders)]

    if len(df_multi) == 0:
        print("⚠️ No multi-item orders found. Apriori cannot be applied.")
    else:
        # Create basket matrix (orders x product categories)
        basket = df_multi.groupby(['order_id', 'product_category_name'])['product_id'].count().unstack().fillna(0)

        # Convert counts to boolean (1 if present, 0 if not)
        basket = basket.astype(bool)

        # Use apriori with lower min_support to capture sparse co-occurrences
        frequent_itemsets = apriori(basket, min_support=0.001, use_colnames=True)

        if frequent_itemsets.empty:
            print("⚠️ No frequent itemsets found even with very low support.")
        else:
            # Generate rules with lower confidence threshold
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.05)

            # Keep only rules with lift > 1
            rules = rules[rules["lift"] > 1]

            if rules.empty:
                print("⚠️ No strong association rules found (lift > 1). Showing top frequent itemsets instead:")
                print(frequent_itemsets.sort_values(by="support", ascending=False).head(10))
            else:
                print("\n📈 Top Association Rules (Sparse OList Data):")
                print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
                      .sort_values(by='lift', ascending=False).head(10))

                # Scatter plot: support vs confidence
                plt.figure(figsize=(10, 6))
                sns.scatterplot(
                    x="support", y="confidence", size="lift", hue="lift",
                    data=rules, sizes=(40, 400), alpha=0.7, palette="viridis"
                )
                plt.title("Apriori Rules: Support vs Confidence (Size = Lift)")
                plt.xlabel("Support")
                plt.ylabel("Confidence")
                plt.legend(title="Lift", bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.tight_layout()
                plt.show()
