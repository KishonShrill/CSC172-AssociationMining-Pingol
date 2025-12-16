# CSC172 Association Rule Mining Project Progress Report
**Student:** [Chriscent Louis June M. Pingol], [2022-0362]  
**Date:** [December 16, 2025]  
**Repository:** https://github.com/KishonShrill/CSC172-AssociationMining-Pingol

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | PhilGEPS data (2020–2025) filtered & cleaned |
| Data Preprocessing | ✅ Completed | Split into yearly buckets for memory optimization |
| EDA & Visualization | ✅ Completed | Global & Yearly charts generated |
| Mining Implementation | ✅ Completed | Switched to **FP-Growth** (faster than Apriori) |
| Rule Evaluation | ⏳ In Progress | Generating "Red Flag" consistency timeline |

## 1. Dataset Progress
- **Source:** PhilGEPS Government Procurement Data (Parquet) 
- **Total Transaction:** ~5.4M raw → Filtered to ~3.06M active awards (2020–2025)
- **Architecture:** Implemented "Yearly Splitting" strategy to handle RAM constraints (processed_baskets_2020.pkl, etc.)
- **Preprocessing applied:**
    - **Hardware Detection**: Auto-switching between "High-Spec" and "Safe Mode".
    - **Vectorization**: Optimized text normalization (10x speedup).
    - **Binning**: Contract amounts categorized (Micro, Small, Medium, Large, Mega).
    - **Quality Control**: Removed "future/error dates" (e.g., typos like year 2034).

**Sample transaction preview:**
```python
[
  "Org: DEPARTMENT OF HEALTH",
  "Loc: METRO MANILA",
  "Cat: MEDICAL SUPPLIES",
  "Amt: Small (50k-1M)",
  "Supplier: ZUELLIG PHARMA"
]
```

## 2. EDA Progress

**Key Findings (so far):**
- **Top Agencies:** Department of Health (DOH), DPWH, and various LGUs dominate volume.
- **Top Suppliers:** Identified high-frequency winners in medical and construction sectors.
- **Amount Distribution:** Majority of contracts fall under "Small (50k-1M)" category.

**Current Metrics:**
| Metric | Value | 
|--------|-------| 
| Processing Year Range | 2020 – 2025 | 
| Date Anomalies Fixed | ~11 records (Years 2026-2034) removed | 
| RAM Usage Strategy | 12GB+ detected → High-Spec Mode Activated |

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| **Memory Overload (OOM)** | ✅ Fixed | Split dataset into 6 separate yearly files instead of one giant matrix. |
| **Slow Preprocessing** | ✅ Fixed | Replaced `.apply()` with Vectorized String Operations. |
| **Bad Data (Time Travel)** | ✅ Fixed | Implemented strict date clamps (2020 <= Year <= 2025). |
| **Warning Spam** | ✅ Fixed | Suppressed `jupyter_client` deprecation warnings. |

## 4. Next Steps (Before Final Submission)
- [ ] Run mining_yearly.py to generate rule sets for all years.
- [ ] Run visualize_timeline.py to create the "Corruption Heatmap" (Consistency Check).
- [ ] Identify top 3 "Suspicious" Agency-Supplier relationships.
- [ ] Record 5-min demo video explaining the "Yearly Consistency" logic.
- [ ] Write README.md with instructions on "High-Spec" vs "Safe Mode".
