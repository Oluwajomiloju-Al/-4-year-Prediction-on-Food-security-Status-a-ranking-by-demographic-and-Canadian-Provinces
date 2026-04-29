# Food Insecurity Prediction 

## Project Overview

This project built a machine larning model that forecasted food insecurity across Canadian provinces by combining historical data, price forecasting, and machine learning.

My objective is to move beyond understanding past trends and instead answer a more valuable question:

**What will happen in the future, and which regions are most at risk?**

The system predicts food insecurity levels from 2023 to 2026, enabling proactive decision-making for policy, business strategy, and social intervention.


## The Problem

Food insecurity is closely tied to rising food prices, but most analyses:
* Focus only on historical data
* Do not simulate future conditions
* Lack clear prioritization of high-risk regions

This creates a gap in decision-making: that there is no simple and scalable way to anticipate where food insecurity will worsen next. Sigh!

## Not to worry: The Solution

This project introduces a two-layer predictive system:

### 1. Price Forecasting (Future Simulation)

Forecasts food prices for each province from 2023 to 2026 using historical trends.

### 2. Impact Prediction

Uses those forecasted prices to estimate:
* Number of food-insecure individuals
* Risk level of each province (Low, Medium, High)

---

## How It Works

### Data Preparation

* Load historical dataset (2018–2022)
* Filter for food-insecure populations
* Aggregate by province and year
* To Compute:

  * Total food insecurity values
  * Average provincial food prices

---

### Step 2: Forecasting Food Prices

A time-series model (ARIMA) is used to:

* Learn patterns in historical food prices
* Capture trends and fluctuations
* Predict future prices (2023–2026)

If forecasting fails, the system defaults to the most recent known price to maintain stability.

---

### Step 3: Training the Prediction Model

A Random Forest machine learning model is trained using:
* Year
* Province (encoded numerically)
* Average food price

Target:

* Number of food-insecure individuals
The model learns how changes in price affect food insecurity.

---

### Step 4: Predicting Future Food Insecurity

* Combine forecasted prices with trained model
* Generate predictions for each province (2023–2026)
* Output estimated number of affected individuals

---

### Step 5: Risk Classification

Predictions are categorized into:

* High Risk: Above 50,000
* Medium Risk: 20,000 – 50,000
* Low Risk: Below 20,000

---

### Step 6: Ranking (2026 Focus)

* Filter predictions for 2026
* Rank provinces by predicted food insecurity
* Select top 10 most affected

---

## Key Results (2026)

Top provinces by predicted food insecurity:

* Ontario: ~67,404 (High Risk)
* Quebec: ~31,348 (Medium Risk)
* Alberta: ~28,604 (Medium Risk)
* British Columbia: ~28,184 (Medium Risk)

Lower-risk provinces include:

* Saskatchewan
* Prince Edward Island
* Nova Scotia
* Manitoba
* Newfoundland and Labrador
* New Brunswick

Total estimated affected individuals (Aggregate of the Top 10 Provinces): 240,627

---

## Key Insight

Larger provinces dominate due to population size.

---

## Technical Approach (Simplified)

* Clean and aggregate historical data
* Forecast future prices using time-series modelling
* Train machine learning model on historical relationships
* Predict future food insecurity outcomes
* Rank and classify results for decision-making

---

## Tools & Technologies

* Python
* Pandas
* NumPy
* Statsmodels (ARIMA)
* Scikit-learn (Random Forest)

---

## Project Structure

```
load_data()          → Loads dataset  
preprocess()         → Cleans and aggregates data  
forecast_prices()    → Predicts future food prices  
train_model()        → Trains Random Forest model  
predict_future()     → Generates predictions  
classify_risk()      → Assigns risk levels  
get_2026_ranking()   → Ranks provinces  
generate_summary()   → Outputs key insights  
display_results()    → Displays results  
run_agent()          → Executes full pipeline  
```

---

## Why This Project Matters

This project demonstrates the shift from:

* Descriptive analytics (what happened)
  to
* Predictive analytics (what will happen)

It provides a scalable framework that can support:

* Government policy decisions
* Retail and pricing strategies
* Supply chain planning
* Social impact initiatives

---

## Future Improvements I would implement

* Add per-capita normalization
* Include more variables (income, inflation, employment)

---

## Final Takeaway

This project shows how data and machine learning can be used not just to analyze problems, but to anticipate and address them before they escalate.

