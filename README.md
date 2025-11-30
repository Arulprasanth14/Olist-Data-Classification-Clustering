# Olist E-Commerce Data Analysis Project

## 📋 Project Overview

This project performs comprehensive data analysis and mining on the **Olist E-Commerce Dataset**, a Brazilian e-commerce marketplace dataset. The project implements various data warehousing and mining techniques including classification, clustering, outlier detection, and association rule mining to extract valuable business insights.

## 🎯 Objectives

- **Customer Satisfaction Prediction**: Classify customers as satisfied or not satisfied based on review scores
- **Customer Segmentation**: Group customers into distinct segments using clustering techniques
- **Outlier Detection**: Identify anomalies in key numerical features
- **Market Basket Analysis**: Discover product association rules using the Apriori algorithm
- **Data Quality Analysis**: Assess and handle missing values in the dataset

## 📊 Dataset

**File**: `olist_merged_dataset.csv`

The merged Olist dataset contains comprehensive e-commerce transaction data including:
- **Order Information**: Order IDs, dates, status
- **Product Details**: Product IDs, categories, prices, photos quantity
- **Customer Reviews**: Review scores (1-5 scale)
- **Payment Information**: Payment values, freight values
- **Temporal Data**: Various timestamps for order lifecycle

**Key Columns**:
- `order_id`: Unique order identifier
- `product_id`: Unique product identifier
- `product_category_name`: Product category
- `review_score`: Customer review score (1-5)
- `price`: Product price
- `payment_value`: Total payment amount
- `freight_value`: Shipping cost
- `product_photos_qty`: Number of product photos

## 🔧 Technologies Used

- **Python 3.x**
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
  - Decision Tree Classifier
  - Naïve Bayes Classifier
  - K-Means Clustering
- **MLxtend**: Association rule mining (Apriori algorithm)
- **Matplotlib & Seaborn**: Data visualization
- **NumPy**: Numerical computations

## 📦 Installation

### Prerequisites

Ensure you have Python 3.7+ installed on your system.

### Required Libraries

Install the required packages using pip:

```bash
pip install pandas scikit-learn matplotlib seaborn mlxtend numpy
```

Or install from requirements file (if available):

```bash
pip install -r requirements.txt
```

## 🚀 Usage

1. **Ensure the dataset file is in the same directory**:
   - Place `olist_merged_dataset.csv` in the project root directory

2. **Run the analysis script**:
   ```bash
   python "Olist Data Analysis.py"
   ```

3. **View the results**:
   - Classification reports will be printed in the console
   - Visualizations will be displayed in separate windows
   - Generated plots include:
     - Missing values percentage bar chart
     - Decision tree visualization
     - Confusion matrices
     - Boxplots for outlier detection
     - Customer segmentation scatter plots
     - Association rules visualization

## 📁 Project Structure

```
merged/
│
├── Olist Data Analysis.py          # Main analysis script
├── olist_merged_dataset.csv        # Merged Olist dataset
├── README.md                        # Project documentation
├── Olist Data Analytics.pptx       # Presentation slides
├── Overall_Analyze.pdf             # Analysis report
│
├── Figure_1.png                    # Generated visualizations
├── Figure_2.png
├── Figure_3.png
├── Figure_4.png
├── Figure_5.png
├── Figure_6.png
│
└── IMG-20250925-WA0010.jpg        # Additional analysis images
    IMG-20250925-WA0011.jpg
    ...
```

## 🔍 Analysis Components

### 1. Data Preprocessing

- **Missing Value Analysis**: Calculates and visualizes the percentage of missing values per column
- **Missing Value Imputation**:
  - Numerical columns: Median imputation
  - Categorical columns: Mode imputation
- **Date Conversion**: Automatically converts date columns to datetime format
- **Label Encoding**: Encodes categorical variables for machine learning models

### 2. Customer Satisfaction Classification

#### Decision Tree Classifier
- **Target Variable**: Customer satisfaction (derived from `review_score >= 4`)
- **Configuration**:
  - Max depth: 4 (to prevent overfitting)
  - Class weights: Balanced (handles imbalanced classes)
  - Train-test split: 80-20 with stratification
- **Outputs**:
  - Classification report (precision, recall, F1-score)
  - Visual decision tree diagram
  - Confusion matrix

#### Naïve Bayes Classifier
- **Algorithm**: Gaussian Naïve Bayes
- **Purpose**: Compare performance with Decision Tree
- **Outputs**:
  - Classification report
  - Confusion matrix visualization

### 3. Outlier Detection

- **Method**: Interquartile Range (IQR) using boxplots
- **Features Analyzed**:
  - `price`
  - `payment_value`
  - `freight_value`
  - `product_photos_qty`
- **Standardization**: Features are scaled using StandardScaler before visualization

### 4. Customer Segmentation

- **Algorithm**: K-Means Clustering
- **Features**: 
  - `payment_value` (monetary value)
  - `review_score` (satisfaction indicator)
- **Clusters**: 4 customer segments
- **Output**: 
  - Cluster centroids (average values per segment)
  - Scatter plot showing customer distribution across segments

### 5. Market Basket Analysis (Association Rules)

- **Algorithm**: Apriori algorithm
- **Focus**: Multi-item orders only
- **Parameters**:
  - Minimum support: 0.001 (low threshold for sparse data)
  - Minimum confidence: 0.05
  - Minimum lift: > 1 (only meaningful associations)
- **Output**:
  - Top 10 association rules sorted by lift
  - Scatter plot: Support vs Confidence (bubble size = Lift)
- **Interpretation**: Identifies products frequently bought together

## 📈 Key Results

### Classification Performance
- Both Decision Tree and Naïve Bayes models are evaluated for customer satisfaction prediction
- Metrics include precision, recall, F1-score, and accuracy for both satisfied and not satisfied classes

### Customer Segments
Four distinct customer segments identified based on:
1. **High Value, High Satisfaction**: Premium customers
2. **High Value, Low Satisfaction**: At-risk customers requiring attention
3. **Low Value, High Satisfaction**: Satisfied budget customers
4. **Low Value, Low Satisfaction**: Opportunity for improvement

### Product Associations
- Discovered product category combinations frequently purchased together
- Rules with lift > 1 indicate meaningful positive associations

## 💡 Business Insights

1. **Customer Satisfaction Drivers**: Decision tree reveals key features influencing customer satisfaction
2. **Segmentation Strategy**: Different marketing strategies can be tailored to each customer segment
3. **Product Recommendations**: Association rules enable cross-selling opportunities
4. **Data Quality**: Missing value analysis helps identify areas needing data collection improvement

## 🔮 Future Enhancements

- [ ] Feature engineering for better model performance
- [ ] Hyperparameter tuning for classification models
- [ ] Additional clustering algorithms (DBSCAN, Hierarchical)
- [ ] Time series analysis for order trends
- [ ] Customer lifetime value (CLV) prediction
- [ ] Integration with business intelligence tools
- [ ] Deployment as a web application or dashboard

## 📝 Notes

- The script uses `encoding='latin1'` for the CSV file to handle special characters
- Date parsing assumes `dayfirst=True` format
- Association rule mining focuses on sparse data with adjusted thresholds
- All visualizations are interactive and displayed using matplotlib

## 📄 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- Olist for providing the e-commerce dataset
- Scikit-learn, Pandas, and MLxtend communities for excellent libraries
- Open-source data science community

---

**Last Updated**: 2025

For questions or suggestions, please refer to the analysis report (`Overall_Analyze.pdf`) or presentation (`Olist Data Analytics.pptx`).

