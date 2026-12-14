# Student Performance Analysis

University Student Performance Analysis and ML Data Preparation System, a minor assignment for **Programming Fundamentals for Artificial Intelligence (PFAI)**.

## Purpose

Analyze and visualize student performance (attendance, study hours, assignment, quiz and final marks) and prepare the data for a future Pass/Fail prediction model. **No ML model is trained in this project.**

## Tools / Libraries

* Python 3
* Pandas
* Matplotlib
* Scikit-learn (`train\_test\_split` only)
* Jupyter Notebook
* Git \& GitHub

## Features

* Dataset of 18 students built as a Pandas DataFrame
* Basic analysis: average/highest/lowest final marks, shape, dtypes, missing values
* Five charts: line, vertical bar, horizontal bar, scatter, histogram
* Written interpretation of the graphs
* `Pass` column (Final\_Marks >= 60 -> 1, otherwise 0), feature matrix `X` and target `y`
* 75/25 train/test split (`random\_state=42`) with verification

## How to Run

```bash
git clone https://github.com/<your-username>/Student\_Performance\_Analysis.git
cd Student\_Performance\_Analysis
pip install -r requirements.txt
jupyter notebook Student\_Performance\_Analysis.ipynb
```

Then choose **Kernel > Restart \& Run All**.

## Project Structure

```
Student\_Performance\_Analysis/
├── Student\_Performance\_Analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Author

*Bashair Shah Kakakhel* 

