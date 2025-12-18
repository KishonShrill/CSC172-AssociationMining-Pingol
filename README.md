# Red Flag Analysis: Mining Procurement Patterns in Philippine Government Contracts
**CSC172 Data Mining and Analysis Final Project** 
*Mindanao State University - Iligan Institute of Technology* 
**Student:** [Chriscent Louis June M. Pingol], [2022-0362]  
**Semester:** [AY 2025-2026 Sem 1]  

## Abstract
This project implements the Apriori algorithms to detect potential corruption and procurement anomalies in the Philippine Government Electronic Procurement System (PhilGEPS) dataset. By analyzing over 3,060,548 procurement transactions from 2020 to 2025, the study identifies statistically improbable relationships between government agencies and suppliers. Key findings include "Red Flag" patterns where specific suppliers win 100% of contracts from certain agencies with Lift scores exceeding 400, suggesting bid rigging or exclusive patronage. The analysis pipeline includes strict data preprocessing, yearly basket creation, and mining for high-confidence/low-support outliers.

## Table of Contents
- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Problem Statement](#11-problem-statement)
  - [1.2 Objectives](#12-objectives)
  - [1.3 Scope and Limitations](#13-scope-and-limitations)
- [2. Dataset Description](#2-dataset-description)
  - [2.1 Source and Acquisition](#21-source-and-acquisition)
  - [2.2 Data Structure](#22-data-structure)
  - [2.3 Sample Transactions](#23-sample-transactions)
- [3. Methodology](#3-methodology)
  - [3.1 Data Preprocessing](#31-data-preprocessing)
  - [3.2 Exploratory Data Analysis](#32-exploratory-data-analysis)
  - [3.3 Mining Implementation](#33-mining-implementation)
  - [3.4 Evaluation Metrics](#34-evaluation-metrics)
- [4. Results](#4-results)
  - [4.1 The "Hall of Shame" (Top Red Flags)](#41-the-hall-of-shame-top-red-flags)
  - [4.2 The Corruption Timeline](#42-the-corruption-timeline)
  - [4.3 Global & Yearly Scatter Maps](#43-global--yearly-scatter-maps)
- [5. Discussion](#5-discussion)
  - [5.1 Forensic Insights](#51-forensic-insights)
  - [5.2 Actionable Recommendations](#52-actionable-recommendations)
  - [5.3 Limitations](#53-limitations)
- [6. Conclusion](#6-conclusion)
- [7. Video Presentation](#7-video-presentation)
- [References](#references)
- [Appendix: Full Results](#appendix-full-results)

---

## 1. Introduction
### 1.1 Problem Statement
Public procurement is vulnerable to corruption, specifically **bid rigging** and **favoritism**, where contracts are tailored for a specific supplier. Traditional audits are slow and manual. This project seeks to answer: *Can we use data mining to automatically flag statistically impossible "exclusive" relationships between government agencies and suppliers?*

### 1.2 Objectives
- Preprocess dirty PhilGEPS data to standardize agency and supplier names.
- Implement Apriori for validation to find frequent Agency-Supplier patterns.
- Identify "Sniper" rules: Low frequency (Support) but near-perfect predictability (Confidence ~1.0).
- Visualize the evolution of these anomalies across different administration periods (2020–2025).

### 1.3 Scope and Limitations
**Scope:** Analysis of active awards in the PhilGEPS database from 2020 to 2025.  
**Limitations:** The analysis detects *statistical anomalies*, not legal proof of guilt. It relies on the accuracy of the data entry in the PhilGEPS system (e.g., misspelled names were cleaned but some may remain).

---

## 2. Dataset Description
### 2.1 Source
- **Dataset:** PhilGEPS Procurement Data (Historical Notices of Award)
- **Source File:** `assets/philgeps.parquet`
- **Volume:** ~5,481,161 transactions (Raw)
- **Time Period:** Historical data up to Present

### 2.2 Key Features (The "Basket")
The raw data contains contract details. We transformed this into a "Market Basket" format where a transaction is not a list of items bought, but a list of **Conditions** (Who, Where, How Much) leading to a **Winner** (Supplier).

To perform Association Mining, each contract is treated as a "transaction basket" containing:
1.  **Organization Name** (Antecedent)
2.  **Area of Delivery** (Context)
3.  **Business Category** (Context)
4.  **Procurement Mode** (Context)
5.  **Contract Amount** (Binned Category)
6.  **Awardee Name** (Consequent)

---

## 3. System Architecture
The following diagram outlines the (updated) data processing pipeline for this project:

```mermaid
graph TD
    A[Raw Data: philgeps.parquet] --> B[1. Preprocessing & Partitioning]
    B --> C[2. Yearly Mining Loop]
    C --> D[3. Global Consolidation]
    D --> E[4. Visualization & Forensics]

    subgraph "Phase 1: Preprocessing (main.py)"
    B1[Hardware Check: Safe Mode vs High Spec]
    B2[Filter: Active Awards 2020-2025]
    B3[Normalization: Clean Org/Supplier Names]
    B4[Binning: Contract Amount -> Micro/Mega]
    B5[Partition: Save processed_baskets_YYYY.pkl]
    end

    subgraph "Phase 2: Mining (mining_yearly.py)"
    C1{Load Yearly Pickle}
    C2[Transaction Encoder]
    C3[FP-Growth Algorithm]
    C4[Filter: Consequent == Supplier Only]
    C5[Calculate Metrics: Lift, Confidence, Support]
    end

    subgraph "Phase 3: Analysis (visualize_rules.py)"
    E1[Bar Chart: Top 10 Red Flags]
    E2[Heatmap: Corruption Timeline]
    E3[Scatter Plot: Sniper vs Shotgun Detection]
    E4[Dashboard: Yearly Top 5 Lists]
    end

    A --> B1 --> B2 --> B3 --> B4 --> B5
    B5 -- Iterates per Year --> C1 --> C2 --> C3 --> C4 --> C5
    C5 -- Appends to List --> D
    D --> E1 & E2 & E3 & E4
```

(Note: If Mermaid diagrams do not render in your viewer, this represents a flow from Data Ingestion -> Year Filtering/Binning -> One-Hot Encoding -> FP-Growth Algorithm -> Rule Evaluation.)

### 3.1 Data Preprocessing
1.  **Hardware-Adaptive Loading:** Implemented a "High-Spec" vs. "Safe Mode" switch to handle RAM constraints.
2.  **Text Normalization:** Standardized variations like "Inc.", "Incorporated", and "Corp." to merge duplicate entities.
3.  **Binning:** Converted continuous `contract_amount` into categorical bins (e.g., `Micro (<50k)`, `Mega (>50M)`).
4.  **Filtering:** Removed incomplete rows (missing Organization or Supplier) but kept rows with missing Reference IDs to capture potential "ghost projects."

### 3.2 Exploratory Data Analysis
- **Top Categories:** Identified that *Construction*, *Office Supplies*, and *Medical Goods* (2020-2021) are the most frequent transaction types.
- **Yearly Splits:** Data was split into yearly pickle files to allow for temporal analysis and efficient memory usage.

### 3.3 Mining Implementation
- **Algorithm:** **FP-Growth** (Primary) for speed and **Apriori** (Secondary) for validation.
- **Supplier-Centric Filtering:** Custom logic was applied to strictly filter rules where the Consequent (RHS) is a **Supplier**.
  - ❌ `Org: LGU Manila` -> `Loc: Metro Manila` (Discarded: Trivial Geography)
  - ✅ `Org: LGU Manila` -> `Supplier: XYZ Trading` (Kept: Potential Favoritism)

### 3.4 Evaluation Metrics
- **Lift:** The primary metric for corruption. A Lift of **100+** implies the agency is 100x more likely to choose this supplier than the market average.
- **Confidence:** Used to find "Sure Wins." If `Confidence = 1.0`, the supplier *never* lost a bid with that agency.

---

## 4. Results

### 4.1 The "Hall of Shame" (Top Red Flags)
![Top 10 Red Flags](results/top_10_red_flags.png)
The chart above displays the Agency-Supplier pairs with the highest **Lift Scores**.  
* **Key Finding:** Rules with **Lift > 400** were detected. This indicates an extreme monopoly where an agency exclusively procures from a single supplier, often for generic goods where competition should exist.

### 4.2 The Corruption Timeline
![Timeline Heatmap](results/corruption_timeline_heatmap.png)
This heatmap tracks the "Top 5 Suspicious Rules" from each year to see their lifespan:
* **The "One-Term Wonders":** Suppliers active only in 2020-2021 (Pandemic/Pre-Election) who vanished in 2023.
* **The "Entrenched":** Suppliers with high lift consistently across all 5 years, suggesting institutional capture.

### 4.3 Global & Yearly Scatter Maps
![Global Scatter Plot](results/rules_scatter_plot_global.png)
* **Left Side (The "Sniper" Zone):** Low Support, High Confidence. These suppliers bid rarely but win 100% of the time. This is the statistical signature of **Bid Rigging**.
* **Right Side (The "Shotgun" Zone):** High Support. These are legitimate large enterprises (e.g., Petron, Meralco).

---

## 5. Discussion

### 5.1 Forensic Insights
1.  **Pandemic Opportunism:** A cluster of high-lift rules appeared solely in 2020 involving "Medical Supplies" and "General Merchandise," likely linked to *Bayanihan Act* funds.
2.  **Small-Value Capture:** The highest lift scores were found in `Micro (<50k)` transactions. This suggests corruption is hiding in small, repetitive purchases to avoid the scrutiny placed on "Mega" contracts.
3.  **Geographic Monopolies:** Certain "General Merchandise" stores serve as the sole supplier for entire municipalities, which is statistically improbable given the generic nature of the goods.

### 5.2 Actionable Recommendations
1.  **Audit the "Snipers":** Prioritize auditing suppliers in the Top-Left of the Scatter Plot (Confidence > 0.9, Support < 0.01).
2.  **Investigate 2022 Drop-offs:** Investigate suppliers who had high activity in 2021 but zero in 2023 for potential links to past administration officials.
3.  **Strict Review for High Lift:** Automatically flag any future contract award if the Agency-Supplier pair has a historical Lift > 50.

### 5.3 Limitations
- **Data Quality:** The system relies on the text input of procurement officers; typos can dilute the strength of some rules.
- **No Family Tree:** The analysis cannot detect nepotism (family relations) directly, only the statistical result of it.

---

## 6. Conclusion
The project successfully demonstrated that Association Analysis is a viable forensic tool for procurement auditing. By moving beyond simple "Top Spender" lists and looking for **high-lift anomalies**, we identified 25+ distinct patterns of probable favoritism. The generated "Yearly Corruption Dashboards" provide a clear, visual evidence trail for auditors to follow.

---

## 7. Video Presentation
[![To be added](demo/CSC172_Final_Presentation_Thumbnail.png)](demo/CSC172_Final_Presentation.mp4)  
*Click above to watch the 5-minute explanation of the findings.*

---

## References
1. PhilGEPS Open Data: https://open.philgeps.gov.ph/
2. Mlxtend Documentation: http://rasbt.github.io/mlxtend/

## Appendix: Full Results
- **Full Rules (CSV):** [results/rules_all_apriori.csv](results/rules_all_apriori.csv)  
- **Yearly Dashboards:** [results/yearly_scatters/](results/yearly_scatters/)
