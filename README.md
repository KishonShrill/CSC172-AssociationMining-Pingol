# Red Flag Analysis: Mining Procurement Patterns in Philippine Government Contracts
**CSC172 Data Mining and Analysis Final Project** *Mindanao State University - Iligan Institute of Technology* 
**Student:** [Chriscent Louis June M. Pingol], [2022-0362]  
**Semester:** [AY 2025-2026 Sem 1]  

## Abstract
*Current Status: Proposal Phase*
This project aims to implement Association Rule Mining (ARM) on the Philippine Government Electronic Procurement System (PhilGEPS) dataset (~5.4M transactions) to uncover potential anomalies in government contracting. By analyzing the co-occurrence of Procuring Entities, Suppliers, Procurement Modes, and Contract Amounts, the study seeks to identify "red flags" suggesting favoritism or bid rigging. The pipeline will utilize Python (pandas, mlxtend) for data preprocessing, binning continuous values, and generating rules using the FP-Growth algorithm.

## Table of Contents
- [1. Introduction](#1-introduction)
  - [1.1 Problem Statement](#11-problem-statement)
  - [1.2 Objectives](#12-objectives)
- [2. Dataset Description](#2-dataset-description)
- [3. System Architecture](#3-system-architecture)
- [4. Project Roadmap](#4-project-roadmap)
- [5. Preliminary Methodology](#5-preliminary-methodology)

---

## 1. Introduction
### 1.1 Problem Statement
Corruption in public procurement often leaves digital footprints in the form of specific patterns—such as a single supplier consistently winning "Negotiated Procurement" contracts from a specific agency without public bidding. This project addresses the difficulty of manually auditing millions of contracts by automating the discovery of these relationships using Association Rule Mining.

### 1.2 Objectives
- **Ingest & Clean:** Preprocess the PhilGEPS dataset to handle inconsistent naming conventions (e.g., "Dept. of Education" vs "DepEd").
- **Transform:** Convert continuous contract amounts into categorical bins (e.g., "Small", "Medium", "Large") suitable for ARM.
- **Mine:** Apply the FP-Growth algorithm to find frequent itemsets of {Agency, Mode, Region, Supplier}.
- **Evaluate:** Filter rules by **Lift > 1.2** and **Confidence > 0.5** to isolate non-trivial associations.

---

## 2. Dataset Description
### 2.1 Source
- **Dataset:** PhilGEPS Procurement Data (Historical Notices of Award)
- **Source File:** `assets/philgeps.parquet`
- **Volume:** ~5,481,161 transactions (Raw)
- **Time Period:** Historical data up to Present

### 2.2 Key Features (The "Basket")
To perform Association Mining, each contract is treated as a "transaction basket" containing:
1.  **Organization Name** (Antecedent)
2.  **Area of Delivery** (Context)
3.  **Business Category** (Context)
4.  **Procurement Mode** (Context)
5.  **Contract Amount** (Binned Category)
6.  **Awardee Name** (Consequent)

---

## 3. System Architecture
The following diagram outlines the data processing pipeline planned for this project:

```mermaid
graph LR
    A[Raw Data: philgeps.parquet] --> B[Preprocessing]
    B --> C[Transaction Encoding]
    C --> D[Association Rule Mining]
    D --> E[Evaluation & Visualization]

    subgraph "1. Preprocessing"
    B1[Filter: Year >= 2023]
    B2[Binning: Contract Amount]
    B3[Cleaning: Normalize Entity Names]
    end

    subgraph "2. Transformation"
    C1[One-Hot Encoding]
    C2[Sparse Matrix Creation]
    end

    subgraph "3. Modeling"
    D1[Algorithm: FP-Growth]
    D2[Metric: Lift > 1.2]
    end

    B --> B1 --> B2 --> B3
    C --> C1 --> C2
    D --> D1 --> D2
```

(Note: If Mermaid diagrams do not render in your viewer, this represents a flow from Data Ingestion -> Year Filtering/Binning -> One-Hot Encoding -> FP-Growth Algorithm -> Rule Evaluation.)

## 4. Project Roadmap
| Phase             | Task                                                         | Status        | Deadline |
|-------------------|--------------------------------------------------------------|---------------|----------|
| I. Proposal       | Dataset Selection, Architecture Design, Proposal.md          | ✅ Completed  | Dec 12   |
| II. Development   | Scripting preprocessing.py, generating initial rules, EDA    | 🚧 In Progress| Dec 16   |
| III. Analysis     | Tuning hyperparameters (support/confidence), interpreting "Red Flags" | 📅 Planned | Dec 17   |
| IV. Final Delivery| Video Demo, Final README, Code Cleanup                       | 📅 Planned    | Dec 19   |

## 5. Preliminary Methodology
_Detailed implementation steps to be added upon completion of Phase II_

### 5.1 Planned Preprocessing
- **Temporal Filtering**: Forcus on 2023-2025 data to manage the 5.4M row volume.
- **Binning Strategy**:
    - `< 1M PHP`: Small Value
    - `1M - 10M PHP`: Medium Value
    - `> 10M PHP`: High Value

### 5.2 Planned Algorithm
- **Libary**: `mlxtend` (Python)
- **Algorithm**: `fpgrowth` (chosen for memory efficiency over Apriori)
- **Target Metrics**: High Lift (indicating a specific link between Agency and Supplier, rather than just popularity).

---

## References
1. PhilGEPS Open Data: https://open.philgeps.gov.ph/
2. Mlxtend Documentation: http://rasbt.github.io/mlxtend/
