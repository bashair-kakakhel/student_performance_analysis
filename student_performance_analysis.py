"""Student Performance Analysis and ML Data Preparation (PFAI Minor Assignment)"""


# # University Student Performance Analysis and ML Data Preparation System
# **Course:** Programming Fundamentals for Artificial Intelligence (PFAI) – Minor Assignment
# 
# | Field | Details |
# |---|---|
# | Student Name | _Bashair Shah Kakakhel_ |
# | Roll Number | _16494_ |
# | Section | _I_ |
# **Libraries:**

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Show all rows when printing DataFrames
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 120)


# ## Part 1: Dataset Creation and Basic Analysis

# Student records stored as a list of tuples, one tuple per student
records = [
    ("S01", "Ali Khan",        92, 4.5, 88, 85, 91),
    ("S02", "Ayesha Malik",    85, 3.8, 82, 78, 80),
    ("S03", "Usman Tariq",     68, 1.5, 55, 50, 48),
    ("S04", "Fatima Noor",     95, 5.0, 92, 90, 96),
    ("S05", "Hamza Ahmed",     72, 2.0, 60, 58, 52),
    ("S06", "Zainab Ali",      88, 4.0, 85, 80, 84),
    ("S07", "Bilal Hussain",   60, 1.0, 45, 40, 35),
    ("S08", "Sara Iqbal",      78, 3.0, 70, 68, 66),
    ("S09", "Omar Farooq",     82, 3.2, 74, 72, 71),
    ("S10", "Hira Aslam",      90, 4.2, 86, 83, 88),
    ("S11", "Daniyal Shah",    70, 2.5, 62, 55, 58),
    ("S12", "Maryam Javed",    96, 4.8, 90, 92, 94),
    ("S13", "Kamran Akmal",    65, 1.8, 50, 48, 45),
    ("S14", "Noor Fatima",     80, 3.5, 76, 70, 74),
    ("S15", "Faisal Rehman",   74, 2.8, 65, 62, 61),
    ("S16", "Amna Siddiqui",   87, 3.9, 80, 77, 79),
    ("S17", "Talha Mehmood",   58, 0.8, 40, 38, 32),
    ("S18", "Iqra Bashir",     83, 3.4, 78, 75, 72),
]
columns = ["Student_ID", "Student_Name", "Attendance", "Study_Hours",
           "Assignment_Marks", "Quiz_Marks", "Final_Marks"]

df = pd.DataFrame(records, columns=columns)

print("Complete dataset:")
df

print("First five records:")
df.head()

# Final_Marks statistics
print(f"Average Final_Marks : {df['Final_Marks'].mean():.2f}")
print(f"Highest Final_Marks : {df['Final_Marks'].max()}")
print(f"Lowest  Final_Marks : {df['Final_Marks'].min()}")

print("Shape (rows, columns):", df.shape)
print("\nColumn names:", list(df.columns))
print("\nData types:")
print(df.dtypes)
print("\nMissing values per column:")
print(df.isnull().sum())


# **Explanation (Part 1):** The DataFrame holds 18 student records with 7 columns. Marks and attendance are integers, study hours are floats, and ID/name are text (`object`). There are no missing values, so no cleaning is needed.


# ## Part 2: Student Performance Visualization


# ### 2.1 Line chart – Final marks (green, circle markers, dashed)

plt.figure(figsize=(12, 5))
plt.plot(df["Student_Name"], df["Final_Marks"], color="green", marker="o",
         linestyle="--", label="Final Marks")
plt.title("Final Marks of Students")
plt.xlabel("Student Name")
plt.ylabel("Final Marks")
plt.xticks(rotation=60, ha="right")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ### 2.2 Vertical bar chart – Final marks (sky blue, width 0.6, values on top)

plt.figure(figsize=(12, 5))
bars = plt.bar(df["Student_Name"], df["Final_Marks"], width=0.6,
               color="skyblue", label="Final Marks")
for bar in bars:                      # print the value above each bar
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             str(bar.get_height()), ha="center", va="bottom", fontsize=9)
plt.title("Comparison of Final Marks")
plt.xlabel("Student Name")
plt.ylabel("Final Marks")
plt.ylim(0, 110)
plt.xticks(rotation=60, ha="right")
plt.grid(axis="y", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()


# ### 2.3 Horizontal bar chart – Attendance (orange, X-axis grid)

plt.figure(figsize=(9, 7))
plt.barh(df["Student_Name"], df["Attendance"], color="orange", label="Attendance %")
plt.axvline(75, color="black", linestyle=":", label="75% threshold")
plt.title("Attendance Percentage of Students")
plt.xlabel("Attendance (%)")
plt.ylabel("Student Name")
plt.grid(axis="x")                    # grid lines along the X-axis only
plt.legend()
plt.tight_layout()
plt.show()


# ### 2.4 Scatter plot – Study hours vs Final marks (red circles, size 100)

plt.figure(figsize=(8, 5))
plt.scatter(df["Study_Hours"], df["Final_Marks"], color="red", marker="o",
            s=100, label="Student")
plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours (per day)")
plt.ylabel("Final Marks")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ### 2.5 Histogram – Final marks (5 bins, purple, black edges)

plt.figure(figsize=(8, 5))
counts, bin_edges, _ = plt.hist(df["Final_Marks"], bins=5, color="purple",
                                edgecolor="black", label="Students")
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.xticks(bin_edges.round(1))
plt.grid(axis="y", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()


# ## Part 3: Data Visualization and Interpretation

# 3.1 Highest and lowest final marks
top = df.loc[df["Final_Marks"].idxmax()]
low = df.loc[df["Final_Marks"].idxmin()]
print(f"Highest: {top['Student_Name']} ({top['Final_Marks']})")
print(f"Lowest : {low['Student_Name']} ({low['Final_Marks']})")

# 3.2 Attendance below 75%
low_att = df[df["Attendance"] < 75][["Student_Name", "Attendance", "Final_Marks"]]
print("\nStudents with attendance below 75%:")
print(low_att.to_string(index=False))

# 3.3 Correlation between study hours and final marks
corr = df["Study_Hours"].corr(df["Final_Marks"])
print(f"\nCorrelation (Study_Hours vs Final_Marks): {corr:.3f}")

# 3.4 Histogram bin with most students
for i, c in enumerate(counts):
    print(f"Marks {bin_edges[i]:.1f} - {bin_edges[i+1]:.1f}: {int(c)} students")


# ### Interpretation
# 
# 1. **Highest / lowest marks:** The line and bar charts show **Fatima Noor (96)** as the top scorer and **Talha Mehmood (32)** as the lowest.
# 2. **Attendance below 75%:** The orange bars to the left of the 75% line show **7 students** – Usman Tariq, Hamza Ahmed, Bilal Hussain, Daniyal Shah, Kamran Akmal, Faisal Rehman and Talha Mehmood. Their final marks (32–61) are all in the lower half of the class.
# 3. **Study hours vs final marks:** The scatter plot rises steadily from bottom-left to top-right, and the correlation is about **0.995** (very strong and positive). Students who study more tend to score higher. However, **correlation does not prove causation**: attendance, prior knowledge, or motivation may influence both study hours and marks, so study time alone cannot be called the cause.
# 4. **Most common marks range:** The histogram shows a **tie** between **70.4–83.2** and **83.2–96.0**, each containing **5 students**.
# 
# ### Observations on overall performance
# - The class average is about **68.1**, and **12 of 18** students score 60 or above, so most of the class passes.
# - Marks are spread widely (32 to 96), and the histogram is slightly weighted toward the upper ranges (10 of 18 students are above 70.4).
# - High attendance, high study hours, and high assignment/quiz marks appear together for the top performers, while the weakest students show low values in all of these.
# - Students with attendance under 75% need academic support, as none of them scored above 61.


# ## Part 4: Preparing Dataset for Machine Learning

# Pass column: 1 = Pass (Final_Marks >= 60), 0 = Fail
df["Pass"] = (df["Final_Marks"] >= 60).astype(int)

feature_columns = ["Attendance", "Study_Hours", "Assignment_Marks", "Quiz_Marks"]
target_column = "Pass"

X = df[feature_columns]   # input features
y = df[target_column]     # target variable

print("Pass column added:")
print(df[["Student_Name", "Final_Marks", "Pass"]].to_string(index=False))

print("X (input features):")
print(X)

print("y (target: Pass = 1, Fail = 0):")
print(y)
print("\nClass balance:")
print(y.value_counts())
# ## Part 5: Training and Testing Data Preparation

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Number of records:")
print("X_train:", len(X_train))
print("X_test :", len(X_test))
print("y_train:", len(y_train))
print("y_test :", len(y_test))
print("Total  :", len(X_train) + len(X_test), "(original:", len(X), ")")

# Verification: row labels (indexes) of features and targets must match
print("Train rows match:", X_train.index.equals(y_train.index))
print("Test rows match :", X_test.index.equals(y_test.index))
print("No overlap between train and test:", set(X_train.index).isdisjoint(X_test.index))

print("\nTraining set (X_train with y_train):")
print(X_train.join(y_train))
print("Testing set (X_test with y_test):")
print(X_test.join(y_test))

