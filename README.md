
# Predictive machine learning model for insurance policies cross-selling

This project is my solution to a machine learning fundamentals task assigned using an insurance cross sell starting dataset containing raw data from a fictitious financial institution operating in the insurance industry. I used Python along with specific machine learning and data science packages like scikit-learn, numpy, pandas, matplotlib and seaborn to developed the entire project from Exploratory Data Analysis, to Data cleaning, machine learning model development and evaluation through Google Colab. This was developed for a first-level post-graduate masters degree program at ProfessionAi.

## Overview and goals

For this task i was provided with an insurance cross sell dataset with raw data composed of 381109 samples each with 11 features split into 10 predictive and 1 response feature. The overall goal for this assignment was to show I had grasped the basics of machine learning and its fundamentals. The .CSV file provided, in accordance to the task end goal, was processed with the following methodology:

- Dataset loading and preliminary analysis;

- Extensive exploratory data analysis split into univariate, bivariate and multivariate analysis. Each feature had to be inspected and analysed in order to understand both the independent composition and the relations which tied the response to the predictive variables.

- Data cleaning phase in which all of the EDA results merge into a cleaned dataset ready for machine learning tasks.

- Development of a linear regression machine learning model to predict which customers will be open to accept a cross-selled insurance policy, having already bought one. 

- Performance evaluation of the model (or models), and final considerations.


## Content

The following content will be provided with this repo:

- insurance_cross_sell.csv - raw dataset containing the data used for this assignment;

- insurance_policies_cross_selling.ipynb - Python notebook developed and commented entirely with Python in Google Colab. 

- requirements.txt - requirements file to load into your notebook in order to install the dependancies


## Repo requirements

The following packages and dependancies were either imported or installed and imported for this notebook: 

```
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from scipy.stats import shapiro, ttest_ind, mannwhitneyu, zscore, norm, mannwhitneyu
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay, roc_auc_score, precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from imblearn.over_sampling import SMOTE
from collections import Counter

%matplotlib inline

pd.options.display.max_columns = None
pd.options.display.max_colwidth = 60
pd.options.display.float_format = "{:,.3f}".format

from matplotlib import rcParams

rcParams["figure.figsize"] = (16, 5)
```

Please note that while not every package might be used into the notebook, i still installed them because of various tests i brought into my assignment before delivering this final version. 

To correctly visualize and use this repo please o as follows:

- clone this repo:

```
 git clone https://github.com/Sandbox1115/insurance-policies-cross-sell.git
```
- open the downloaded repo and the insurance_policies_cross_selling.ipynb file into your favourite coding suite for python. If you are using Google Colab just open the notebook in Google Colab and upload the remaining content in your content folder.

- load the requirements .txt file as follows

```
!pip install -r requirements.txt
```

The required dependancies should now install into your kernel and your space should be ready to execute the notebook.
## Credits and Contributions

This project was developed by Sandbox1115.

If you have any question, advice, or want to share your own findings and solution to this project raw dataset please get in touch, i'd be glad to evaluate your work and grow up professionally toghether.

### License

You are allowed to share and adapt this project by copying, redistributing, remixing, transforming or building on the original content made by me through the **Creative Commons Attribution-NonCommercial 4.0 International CC BY-NC 4.0** License. Please do not forget attrbituion the the original content creator. 
s