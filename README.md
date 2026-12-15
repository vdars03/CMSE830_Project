# Student Performance Explorer

**CMSE 830 — Fall 2026 | Michigan State University | Vibu Darshan**

An interactive Streamlit data science product investigating how academic information availability and the treatment of unusual zero grades affect final mathematics grade prediction.

- [Live application](https://darshanv830project.streamlit.app/)
- [GitHub repository](https://github.com/vdars03/CMSE830_Project)

## 1. Project Overview

The project combines exploratory data analysis, data-quality investigation, feature engineering, supervised regression, model validation, diagnostic visualization and sensitivity analysis. It is intended for educators, students, academic advisors and data science learners exploring aggregate academic patterns, not for high-stakes individual student decisions.

## 2. Research Questions

1. How do study habits, attendance, previous failures and educational support relate to final grades?
2. How does treating unusual zero final grades differently affect observed relationships and predictive performance?
3. How much predictive information is gained from absences and previous academic grades?
4. Which regression algorithms perform best under different information-availability scenarios?
5. Which features contribute most to predictions, and where do the models make their largest errors?

## 3. Dataset and Data Quality

The UCI Student Performance mathematics dataset (`student-mat.csv`) contains 395 student records and 33 original variables from two Portuguese secondary schools. The semicolon-delimited dataset includes demographic, social, behavioral and academic information. The target is `G3`, the final mathematics grade on a 0–20 scale. `G1` and `G2` are earlier grading-period grades.

The data audit examines missing values, duplicate records, variable types, unique values and unusual grade outcomes. There are no missing values or duplicate records, but 38 students have zero final grades. Of these, 25 have positive second-period grades. These outcomes are flagged for investigation, not assumed to be missing or invalid.

| Scenario | Treatment | Students | Train | Test |
|---|---|---:|---:|---:|
| A | All records | 395 | 316 | 79 |
| B | Exclude records with G3 = 0 and G2 > 0 | 370 | 295 | 75 |
| C | Exclude all zero final grades | 357 | 283 | 74 |

Scenario A is the primary analysis. Scenarios B and C are sensitivity analyses, not recommended data-cleaning rules for deployment.

## 4. Application Navigation

| Page | Purpose |
|---|---|
| Home | Research question, dataset overview and primary model metrics |
| Explore Data | Interactive descriptive analysis, filters, correlations, attendance, study time, failures, support, grade progression and academic risk |
| Data Quality & Preparation | Data audit, zero-grade investigation, scenario definitions, engineered features and preprocessing |
| Analysis & Modeling | Cross-validation results, model comparisons, selected-model test metrics and baselines |
| Model Diagnostics | Actual-versus-predicted plots, residuals, permutation importance and grade-group errors |
| Sensitivity & Findings | Scenario comparisons, feature availability and main conclusions |
| Limitations & Documentation | Responsible interpretation, reproducibility and future work |

The descriptive analyses use the CSV interactively. Model tables and diagnostic figures are saved outputs from the analytical notebook embedded in `app.py`; the dashboard does not retrain models. Diagnostic figures have explicitly labeled scopes and do not all change with the scenario selector.

## 5. Exploratory Data Analysis

Histograms, boxplots, bar charts, scatterplots, group summaries and Spearman correlations examine grade distributions and relationships with student characteristics. Comparisons across the three scenarios reveal how unusual zero grades affect descriptive conclusions. Academic risk summaries use final grades below 10. Small groups and observational associations require cautious interpretation.

For example, the Spearman association between absences and final grades changes from 0.018 in Scenario A to −0.143 in B and −0.244 in C. This illustrates sensitivity to the treatment of zero-grade outcomes, not a causal effect of attendance.

## 6. Feature Engineering and Preprocessing

| Engineered feature | Definition |
|---|---|
| parent_edu | (Medu + Fedu) / 2 |
| alcohol_avg | (5 × Dalc + 2 × Walc) / 7 |
| support_count | Sum of school and family educational support indicators |
| previous_avg | (G1 + G2) / 2 |
| previous_change | G2 − G1 |

| Feature set | Information available | Features before encoding |
|---|---|---:|
| F1 | Without previous grades or absences | 32 |
| F2 | F1 plus absences | 33 |
| F3 | F2 plus G1, G2, previous_avg and previous_change | 37 |

Numerical preprocessing uses median imputation and standardization. Categorical preprocessing uses most-frequent imputation and one-hot encoding with unknown categories ignored. Preprocessing is fitted inside scikit-learn training pipelines. G3 and features derived from G3 are excluded from predictors. Previous grades and absence totals must be available at the intended prediction time.

## 7. Predictive Modeling and Validation

The notebook evaluates a mean-prediction baseline and four regression algorithms: Linear Regression, Ridge Regression, Random Forest and Gradient Boosting. Four algorithms across three feature sets and three scenarios produce 36 model configurations, before counting hyperparameter combinations.

The original 80/20 train/test split uses random_state=42. Student assignments are preserved across scenarios by filtering the original split. Five-fold shuffled cross-validation on training data uses the same seed. GridSearchCV selects hyperparameters using mean validation MAE; the lowest CV MAE identifies the selected algorithm within each scenario and feature set. Held-out test observations are used for evaluation, not tuning.

The tuning grids include Ridge alpha (0.1, 1, 10, 50, 100), Random Forest maximum depth (3, 5, 10, unrestricted) and minimum leaf size (1, 3, 5), and Gradient Boosting estimator count (50, 100, 200), maximum depth (2, 3) and learning rate (0.05, 0.1).

Evaluation metrics: MAE measures average absolute error in grade points; RMSE gives larger errors greater weight; R² measures performance relative to a constant-mean reference. Lower MAE/RMSE and higher R² are generally preferable.

## 8. Results and Final Model Selection

### Selected models using previous grades (F3)

| Scenario | Model | CV MAE | Train MAE | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|
| A | Gradient Boosting | 1.008 | 0.605 | 1.130 | 1.918 | 0.821 |
| B | Ridge Regression | 0.652 | 0.576 | 0.704 | 0.912 | 0.945 |
| C | Ridge Regression | 0.688 | 0.580 | 0.710 | 0.907 | 0.939 |

The primary model is Scenario A, F3, Gradient Boosting. It retains all observed outcomes rather than making unsupported assumptions about zero grades. On its 79 test students, 62.025% of predictions are within one grade point and 89.873% are within two points.

### Effect of feature availability (test MAE)

| Scenario | F1 | F2 | F3 |
|---|---:|---:|---:|
| A | 3.406 | 3.299 | 1.130 |
| B | 2.864 | 2.853 | 0.704 |
| C | 2.687 | 2.737 | 0.710 |

For Scenario A, the observed MAE reduction is 3.126% from F1 to F2 and 65.741% from F2 to F3. Across all scenarios, previous grades provide the largest observed predictive improvement. These comparisons use selected algorithms, so differences reflect both feature availability and model selection.

## 9. Model Diagnostics and Sensitivity Analysis

Actual-versus-predicted scatterplots and residual distributions examine prediction accuracy and systematic errors. Residuals are actual minus predicted grades. Permutation importance measures the increase in held-out MAE after shuffling an original input feature, using 30 repetitions for Scenario A. Previous failures are the leading feature in F1; G2 and previous_avg dominate F3. Correlated features can share importance, and importance is not evidence of causation.

| Primary test subgroup | Students | MAE | Share of total absolute error |
|---|---:|---:|---:|
| Nonzero final grade | 74 | 0.950 | 78.757% |
| Zero final grade | 5 | 3.794 | 21.243% |

Zero-grade students represent only 6.33% of the primary test set but account for 21.243% of total absolute error. Their small sample size limits the strength of subgroup conclusions.

Excluding unusual zeros reduces observed F3 test MAE to 0.704, but the evaluated population and selected algorithm also change. This does not establish that the removed records are invalid or that removal improves predictions for all students.

## 10. Limitations and Future Work

- The dataset is small and specific to two schools; external generalizability is unverified.
- The reasons for zero final grades are unknown.
- Observational associations and model importance do not establish causation.
- Previous grades and absence totals may be unavailable for early intervention.
- A single held-out split and internal cross-validation do not guarantee external performance.
- The dashboard's saved model results apply to the submitted notebook and original dataset.
- Future work includes external validation, investigating zero-grade outcomes, and developing separate early- and late-intervention models.

## 11. Project Structure

```text
CMSE830_Project/
├── app.py
├── Final_Project_Analysis.ipynb
├── student-mat.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## 12. Installation and Reproducibility

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/vdars03/CMSE830_Project.git
cd CMSE830_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. Keep the CSV in the same directory as the application. To reproduce the analysis, launch `jupyter lab`, open `Final_Project_Analysis.ipynb` and run all cells in order. Grid search can take considerable time. The notebook contains the training, tuning, evaluation and diagnostic workflow; regenerating notebook outputs does not automatically refresh the embedded dashboard results. Fixed random seeds support reproducibility, although library versions can affect numerical results.

## 13. Deployment

The application uses Streamlit Community Cloud with `app.py` as the entry point. The updated seven-page application has been tested locally. After uploading the final files to GitHub, verify the deployed version in a browser.

## 14. AI Use Disclosure

I used ChatGPT (OpenAI, GPT-6 family, including GPT-6.2) to assist with project planning, Python programming, debugging, feature engineering, model evaluation, Streamlit development, and technical documentation.

Representative prompts included developing regression models, implementing cross-validation, investigating zero-grade observations, creating interactive visualizations, integrating analytical results into Streamlit, and updating the README.

I verified AI-generated code by executing the analytical notebook, examining model outputs, checking evaluation metrics, and testing all seven application pages locally. I refined the application interface, corrected implementation errors, and adjusted visualizations based on testing.

My contributions included selecting the dataset and research question, executing the analysis, reviewing modeling decisions, testing the application, and managing GitHub and Streamlit deployment.

## 15. References

Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. Proceedings of FUture BUsiness TEChnology (FUBUTEC).

UCI Machine Learning Repository. [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
