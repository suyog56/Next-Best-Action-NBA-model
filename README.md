for Standard Bank

Modern customer analytics and personalization systems use a wide variety of methods that help to reveal and quantify customer preferences and intent, making marketing messages, ads, offers, and recommendations more relevant and engaging. However, most of these methods are designed to optimize only one immediate interaction with a customer and use objective functions defined through metrics like a click-through rate (CTR) or conversion rate (CR). This problem can be particularly important in industries like retail banking and telecom where customer relationships evolve over long periods of time.

In this project we must combine high performing classification engine with recommendation engine. This Project consists of two stages: Stage-1: Classification Engine: Create High Performing Classification Engine(Which Classifies Churn customer or non-churn customer based on data provided) Stage-2: Recommendation Engine: Create a dummy dataset related to Types of Churn customers and right product recommendation to make them non churn customers. Note1: Recommendations need to increase more conversion rate, so we can convert churn customers into non-churn customers. Note2: With improper classification engine, we can make this Next Best Action project successful. So, make sure classification engine going to give high quality performance.

Submit the Script, Dummy Dataset for Recommendation engine & PowerPoint

Got it ✅ You’re building a **Next Best Action (NBA) model** :

1. **Stage 1 – Classification Engine**: Predict churn (churn vs. non-churn customers).
2. **Stage 2 – Recommendation Engine**: Generate tailored product recommendations for churn customers to convert them back.
3. **Deliverables**: Python script, dummy dataset for recommendations, and PowerPoint presentation.

## **Stage 1: Classification Engine**

We’ll use the dataset you’ve been pasting (`data.xlsx`) to train a **binary classifier**.

**Steps:**

* Preprocess the dataset (handle missing values, encode categorical vars like `Status`, `CUS_Gender_MALE`).
* Define target variable: `CUS_Target` (churn vs. non-churn).
* Split into train/test.
* Train models (Logistic Regression, Random Forest, XGBoost).
* Pick the **best model** based on accuracy, precision, recall, F1-score, and ROC-AUC.
* Save model for use in the NBA system.

---

## **Stage 2: Recommendation Engine**

We’ll create a **dummy dataset** for recommendations, linking **customer churn segments** with **personalized products**.

**Example Churn Segments & Recommendations:**

| Churn_Segment        | Reason for Churn               | Recommended Product/Action        |
| -------------------- | ------------------------------ | --------------------------------- |
| Low Engagement       | Very few transactions          | Offer Cashback Debit Card         |
| High Debt Load       | High debit, low repayment      | Debt Restructuring Loan           |
| Salary Not Linked    | No salary credits              | Salary Account + Bonus Interest   |
| Competing Bank Usage | Low debit, high credit outside | Cross-bank fee waiver + Loyalty   |
| Dormant Account      | No activity in 6+ months       | Free Account Reactivation + Bonus |
| Digital Averse       | No mobile app usage            | Personalized Onboarding to App    |
| High Value at Risk   | High income, low engagement    | Premium Banking Benefits          |

We can generate a **CSV dummy dataset** like:

```csv
Customer_ID,Churn_Segment,Recommended_Product,Expected_Conversion_Rate
1,Low Engagement,Cashback Debit Card,0.75
2,High Debt Load,Debt Restructuring Loan,0.80
3,Salary Not Linked,Salary Account with Bonus,0.65
4,Competing Bank Usage,Cross-bank Fee Waiver,0.70
5,Dormant Account,Reactivation Bonus,0.60
6,Digital Averse,Mobile App Onboarding,0.68
7,High Value at Risk,Premium Banking Benefits,0.85
```

---

## **PowerPoint (Executive Storyline)**

Slides could include:

1. **Project Overview** – Why NBA matters for Standard Bank.
2. **Stage 1: Classification Engine** – Process, model selection, accuracy results.
3. **Stage 2: Recommendation Engine** – Churn segments, dummy dataset, recommended actions.
4. **How NBA Improves Conversion** – Example customer journeys.
5. **Next Steps** – Integration with CRM, scaling recommendations.


* A ready-to-run script.
* A dummy CSV dataset.
* A PPT deck you can finalize with visuals & metrics.

Would you like me to prepare all three now?
