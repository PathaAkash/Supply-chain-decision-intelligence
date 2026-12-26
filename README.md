# Supply Chain Decision Intelligence Control Tower

An end-to-end supply chain analytics and machine learning project combining **delivery delay prediction**, **risk–profit decision prioritization**, and **inventory optimization** inside an interactive **4-page Power BI Control Tower**.

## Business Problem
Global supply chains lose margin to late deliveries and inefficient inventory buffers. Across **181K historical orders ( in total sales)**, the **actual late delivery rate is 54.8%**. This project answers:
1. **Which orders are most likely to arrive late?** (ML classification)
2. **Which late orders actually deserve expedited shipping?** (Risk–profit decision matrix)
3. **How much safety stock and reorder buffer should each category hold?** (Inventory optimization)

## Key Results & Model Benchmark
| Model | Accuracy | F1 | Precision | Recall | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.74** | **0.72** | 0.88 | **0.61** | **0.84** | **0.88** |
| Random Forest | 0.74 | 0.71 | **0.90** | 0.59 | 0.82 | 0.87 |
| Logistic Regression | 0.73 | 0.70 | 0.89 | 0.57 | 0.77 | 0.84 |

* **Calibration check:** Actual Late Rate (**54.8%**) vs. Avg Predicted Risk (**54.9%**).
* **Best Model:** **XGBoost** (0.84 ROC-AUC, 0.88 PR-AUC, 0.72 F1).

## Dashboard Overview
![Executive Overview](screenshots/page1_overview.png)
![Decision Matrix](screenshots/page2_decision_matrix.png)
![Inventory Optimization](screenshots/page3_inventory.png)
![Model Comparison](screenshots/page4_models.png)

1. **Executive Overview:** KPI cards, order_year / Shipping Mode / Market slicers, late rate by shipping mode, sales & profit trend, global map, and Top 5 categories by late rate.
2. **Decision Matrix:** Action breakdown donut, risk–profit scatter matrix, and prioritized Expedite / Prioritize action queue.
3. **Inventory Optimization:** Category-level safety_stock, eorder_point, and EOQ comparison and summary table.
4. **Model Comparison:** Side-by-side benchmark chart and metrics table for XGBoost, Random Forest, and Logistic Regression.

## Tech Stack
* **Python:** Data cleaning, feature engineering, ML modeling (XGBoost, Random Forest, Logistic Regression), and inventory math (EOQ, Safety Stock, Reorder Point)
* **Power BI Desktop & DAX:** 4-page interactive Control Tower dashboard
