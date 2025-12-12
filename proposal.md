# CSC172 Association Rule Mining Project Proposal
**Student:** [Chriscent Louis June M. Pingol], [2022-0362]
**Date:** December 12, 2025

## 1. Project Title
**Red Flag Analysis: Mining Procurement Patterns in Philippine Government Contracts**

## 2. Problem Statement
Corruption in public procurement often manifests through collusive patterns, such as bid-rigging or favoritism, where specific agencies repeatedly award contracts to specific suppliers under questionable modalities. Traditional auditing is manual and slow. This project applies Association Rule Mining (ARM) to Philippine Government Electronic Procurement System (PhilGEPS) data to uncover hidden co-occurrences between procuring entities, regions, business categories, and winning contractors.

## 3. Objectives
- Ingest and preprocess the PhilGEPS dataset (5.4M+ transactions).
- Perform Exploratory Data Analysis (EDA) to understand distribution of contract amounts and top spending agencies.
- Implement Association Rule Mining (Apriori/FP-Growth) to generate rules linking Agencies, Locations, and Contract Amounts to specific Suppliers.
- Interpret "High Confidence" and "High Lift" rules to identify potential procurement anomalies.

## 4. Dataset Plan
- **Source:** Local dataset `assets/philgeps.parquet` (Originally from PhilGEPS Open Data).
    - `Stored in: https://huggingface.co/datasets/bettergovph/philgeps-data`
    - `Downloaded from: https://data.bettergov.ph/datasets/5/resources/15`
- **Volume:** ~5.48 Million rows (Historical procurement notices).
- **Key Features:**
  - `organization_name` (The Agency)
  - `awardee_name` (The Supplier/Winner)
  - `contract_amount` (Value of the project)
  - `area_of_delivery` (Region/Location)
  - `business_category` (Industry type, e.g., Construction, IT)
  - `award_date` (Used for temporal filtering)

## 5. Technical Approach
- **Preprocessing:**
  - **Temporal Filtering:** Filter for `award_date >= 2023` to focus on recent trends and manage memory usage.
  - **Binning:** Convert continuous `contract_amount` into categorical bins (e.g., "Micro", "Small", "Medium", "Large") to make it compatible with ARM.
  - **Basket Construction:** Create transaction "baskets" by prefixing features (e.g., `Org: DPWH`, `Loc: Metro Manila`, `Amt: >10M`).
  - **Cleaning:** Normalize text to handle variations in agency/supplier names.
- **Algorithm:**
  - **FP-Growth:** Selected over Apriori for efficiency given the large dataset size.
  - **Metrics:** Filter rules by Lift > 1.2 to find non-trivial associations.
- **Framework:** Python (pandas for Parquet handling, MLxtend for ARM).
- **Environment:** Jupyter Notebook.

## 6. Expected Challenges & Mitigations
- **Challenge:** Computational Resource Limits (Memory/RAM).
  - *Mitigation:* The dataset has 5M+ rows. I will sample the data by filtering for specific years (2023-2025) or specific high-risk regions (e.g., NCR) to keep the matrix manageable.

- **Challenge:** High Cardinality (Too many unique Supplier Names).
  - *Mitigation:* Filter out suppliers with very low frequency (support < 0.001) to focus on repeat winners, as one-off contracts are less relevant for finding patterns.

- **Challenge:** "Trivial" Rules (e.g., Construction -> Hardware).
  - *Mitigation:* Focus analysis on rules where the Consequent is a specific `Supplier` or `Agency`, rather than generic categories.
