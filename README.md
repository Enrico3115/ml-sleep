# Sleep Debt & Screen Time: Fatigue Modeling

Exploratory data analysis and regression modeling for predicting next-day fatigue from sleep habits and late-night phone use.

## Dataset

- **Target:** `next_day_fatigue_score` (regression)
- **Source:** [Sleep Debt and Screen Time: Late Night Phone Habits](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits)
- The notebook loads the dataset through the Kaggle API. The dataset is stored under `data/`, which is ignored by Git.

## Project structure

```text
├── data/                                  # Downloaded dataset (not versioned)
├── models/                                # Generated model artifacts
├── notebooks/
│   └── sleep_analysis_and_modeling.ipynb  # EDA and machine learning workflow
├── src/
│   ├── download_data.py                   # Kaggle download and data loading
│   ├── eda.py                             # Reusable exploratory analysis helpers
│   ├── modeling_utils.py                  # Preprocessing, screening, tuning, and modeling helpers
│   └── __init__.py                        # Public package exports
├── .env                                   # Kaggle credentials (local only)
├── .gitignore
├── README.md
└── requirements.txt
```

## Notebook workflow

The notebook `notebooks/sleep_analysis_and_modeling.ipynb` contains two main sections:

1. **Exploratory Data Analysis:** loads and inspects the dataset, splits the data, and explores feature distributions and relationships.
2. **Modeling:** reviews outliers, compares regression pipelines with cross-validation, evaluates feature variants, fine-tunes leading candidates with randomized search, evaluates the selected model on the held-out test set, and saves it as `models/best_fatigue_model.joblib`.

Reusable modeling helpers are in `src/modeling_utils.py`. 

## Setup and run

1. Clone the repository and create a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install the project dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure Kaggle credentials in a `.env` file at the project root:

   ```text
   KAGGLE_API_TOKEN=your_kaggle_token_here
   ```

4. Start Jupyter and run the notebook from top to bottom:

   ```powershell
   jupyter lab
   ```

   Open `notebooks/sleep_analysis_and_modeling.ipynb`. The notebook locates the project root and calls the data loader in `src/download_data.py`.

## Generated files and version control

Downloaded data and serialized `.joblib` models are excluded from version control. Running the final notebook cells creates `models/best_fatigue_model.joblib` locally.
