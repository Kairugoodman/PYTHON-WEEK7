import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns

#=============================================
#Task 1: Load and Explore the Dataset combined with error handling
#=============================================

try:
    # === Load dataset ===
    df = pd.read_csv("Archive/iris.csv")
    print(" File loaded successfully!")

    # === Check for missing values ===
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    if df.isnull().values.any():
        # Fill numeric columns with their mean
        df = df.fillna(df.mean(numeric_only=True))

        # Fill categorical columns with mode
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].fillna(df[col].mode()[0])
        print("\n⚠ Missing values were found and have been filled.")
    else:
        print("\n No missing values found.")

    # === Check and fix data types ===
    try:
        df["sepal_length"] = pd.to_numeric(df["sepal_length"])
        df["petal_length"] = pd.to_numeric(df["petal_length"])
    except Exception as e:
        print(f"\n⚠ Warning: Could not convert data types: {e}")

except FileNotFoundError:
    print("❌ Error: File not found. Please check the file path.")
except pd.errors.EmptyDataError:
    print("❌ Error: The file is empty.")
except pd.errors.ParserError:
    print("❌ Error: File could not be parsed (check CSV format).")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")


#display the first 10 rows
print(df.head(10))

#Explore the structure of the dataset by checking the data types and any missing values.

# 1. Check the shape (rows, columns)
print("Shape:", df.shape)

# 2. Check column names and data types
print("\nData Types:")
print(df.dtypes)

# 3. Quick info summary
print("\nInfo:")
print(df.info())

# 4.Check if there are any missing values
print("\nMissing Values:")
print(df.isnull().sum())

#cleaning the dataset by dropping or fillng values
#in our case there were no missing values so
df_cleaned = df.dropna()   # Nothing gets dropped
# OR
df_cleaned = df.fillna(0)  # Nothing gets filled

#=========================================
#Task 2: Basic Data Analysis
#===========================================

# 1. Compute the basic statistics of the numerical columns using .describe()

print(df.describe())


# 2. Group by species and compute the mean of numeric columns
group_means = df.groupby("species").mean(numeric_only=True)

print(group_means)

#3.findings
#The Setosa species has the smallest petals and relatively wider sepals.
#Versicolor has medium-sized petals and acts as a middle ground between the other two species.
#Virginica shows the largest petals and longest sepals, making it the most distinct in size.

#=====================================
#Task 3: Data Visualization
#=======================================

# Apply Seaborn theme to all plots
sns.set_theme(style="whitegrid")

# 1. Line Chart
plt.plot(df.index, df["sepal_length"])
plt.title("Trend of Sepal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length")
plt.show()

# 2. Bar chart(average petal length per species)

species_means = df.groupby("species")['petal_length'].mean()

species_means.plot(kind='bar', color= "grey") 
plt.title('Average Petal Lenth Per Species')
plt.xlabel('species')
plt.ylabel("average petal lenth")
plt.show()

# 3.Histogram (distribution of sepal width)
sns.histplot(
    df["sepal_width"], # the data column to plot
    bins=20, # number of bins (intervals) for the histogram
    kde=True, #smooth KDE curve drawn on top, giving a sense of the overall distribution shape
     color="purple") # set the color of the bars and KDE line
df["sepal_width"].plot(kind="hist", bins=20, edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width")
plt.show()

#4. Scatter Plot - sepal length vs. petal length

#applied seaborn
sns.scatterplot(
    x="sepal_length", 
    y="petal_length", 
    hue="species",        # gives each species its own color
    data=df, 
    palette="Set1",       # color palette (try "Set2", "Dark2", etc.)
    alpha=0.7             # transparency for overlapping points
)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.show()

