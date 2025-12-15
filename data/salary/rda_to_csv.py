# Import libraries
import pandas as pd
import pyreadr # to read .rda file

# Load the data from the .rda file
result = pyreadr.read_r('salary-alr3.rda')
df = result['salary']       # pandas dataframe

# Save the DataFrame to a CSV file
df.to_csv('salary-alr3.csv', index=False)  # Setting index to False to exclude the index column