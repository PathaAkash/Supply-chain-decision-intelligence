# Supply Chain Decision Intelligence Control Tower — End-to-End Project Documentation

## 1. Executive Summary
An end-to-end supply chain analytics and machine learning system analyzing **181K historical orders ( total sales,  profit)** to shift operations from reactive reporting to **proactive, profit-aware decision intelligence**. It combines delivery delay prediction (**XGBoost, 0.84 ROC-AUC**), a **risk–profit decision matrix**, and **category-level inventory optimization** inside a **4-page interactive Power BI Control Tower**.

## 2. Problem Statement
Global supply chains lose significant margin and customer trust due to:
* **High Late Delivery Rates:** Across 181K historical orders, **54.8%** arrived late—yet standard dashboards only report delays *after* they happen.
* **Inefficient Prioritization:** Treating every potentially late order the same wastes expedited shipping budget on low-margin orders while high-profit orders slip.
* **Static Inventory Buffers:** Without data-driven safety stock and reorder points, fast-moving and high-lead-time categories risk stockouts or excess holding costs.

## 3. Solution Architecture
1. **Predict (ML Classification):** Benchmarked **XGBoost**, **Random Forest**, and **Logistic Regression** to output calibrated predicted_delay_prob (**54.8% Actual Late Rate** vs. **54.9% Avg Predicted Risk**).
2. **Decide (Risk–Profit Matrix):** Paired predicted_delay_prob with Order Profit Per Order to assign each order an action: Expedite / Prioritize, Standard Fast-Track, Re-route / Consolidate, or Automate Standard.
3. **Optimize (Inventory Math):** Calculated category-level safety_stock, eorder_point, and **EOQ** from nnual_demand and vg_lead_time.
4. **Visualize (4-Page Power BI Control Tower):**
   * Page 1: **Executive Overview**
   * Page 2: **Decision Matrix**
   * Page 3: **Inventory Optimization**
   * Page 4: **Model Comparison**

## 4. What Makes This Project Different
* **End-to-End Integration:** Raw data → feature engineering → saved model (est_risk_model.joblib) → decision engine → inventory math → Power BI Control Tower in one repo.
* **Action Over Accuracy:** Pairs ML delay probability with **order profit** so teams know *which* orders deserve expedited shipping.
* **Model Calibration & Rigor:** Evaluated 3 algorithms across 6 metrics and verified real-world calibration (**54.8% actual** vs. **54.9% predicted**).
* **Executive-Ready UX:** Clean 4-page layout with KPI cards, dropdown slicers, and Top-N filtering.

## 5. Key Results & Model Benchmark
| Model | Accuracy | F1 | Precision | Recall | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.74** | **0.72** | 0.88 | **0.61** | **0.84** | **0.88** |
| Random Forest | 0.74 | 0.71 | **0.90** | 0.59 | 0.82 | 0.87 |
| Logistic Regression | 0.73 | 0.70 | 0.89 | 0.57 | 0.77 | 0.84 |

## 6. Strategic Recommendations
1. **Audit First Class & Second Class SLAs:** Renegotiate carrier SLAs or adjust promised delivery windows on the highest-delay shipping modes.
2. **Focus Expedited Spend on High-Profit, High-Risk Orders:** Use Page 2's Expedite / Prioritize queue to intervene selectively.
3. **Adopt Dynamic Safety Stock & Reorder Points:** Replace flat buffers with category-level safety_stock, eorder_point, and EOQ targets from Page 3.
4. **Target Top 5 Late Categories First:** Prioritize root-cause supplier and fulfillment reviews on the worst-performing categories.
5. **Deploy Real-Time Scoring:** Integrate est_risk_model.joblib into order-intake pipelines to flag risky orders immediately.
