## NAME: Nivash P
## REGISTER NUMBER: 212225230203

## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:

STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Encoding for the feature in the data set.

STEP 4:Apply Feature Transformation for the feature in the data set.

STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

df = pd.read_csv('/content/Encoding Data (1).csv')
df
```

<img width="616" height="527" alt="image" src="https://github.com/user-attachments/assets/4954afb9-753d-444e-8800-f11d32e6d29a" />

```
from sklearn.preprocessing import OrdinalEncoder

pm = ['Hot', 'Warm', 'Cold']

e1 = OrdinalEncoder(categories=[pm])

e1.fit_transform(df[['ord_2']])

```
<img width="933" height="413" alt="image" src="https://github.com/user-attachments/assets/7105e384-5b71-454f-b819-c6a13fa01d64" />

```
df['bo2'] = e1.fit_transform(df[['ord_2']])

df

```
<img width="862" height="548" alt="image" src="https://github.com/user-attachments/assets/038b3019-4735-4a8e-ab28-86aa05ec2eb8" />

```
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

dfc = df.copy()
dfc['ord_2'] = le.fit_transform(dfc['ord_2'])

dfc

```
<img width="1177" height="687" alt="image" src="https://github.com/user-attachments/assets/b6564728-c6be-4fea-90e3-a7bce7502226" />

```
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False)

df2 = df.copy()
enc = pd.DataFrame(ohe.fit_transform(df2[['nom_0']]))

df2 = pd.concat([df2, enc], axis=1)
df2

```

<img width="967" height="690" alt="image" src="https://github.com/user-attachments/assets/143cdf68-022b-4f5b-9ccf-437161a34f58" />

```
df3 = df.copy()

df3 = pd.get_dummies(df3, columns=['nom_0'])

df3
```

<img width="1128" height="595" alt="image" src="https://github.com/user-attachments/assets/c0ebf22e-0ef5-4a25-a2d5-0c2fe8f35f2d" />

```
!pip install --upgrade category_encoders

```
<img width="1312" height="345" alt="image" src="https://github.com/user-attachments/assets/92cd7a1c-cca5-454b-9bf4-8f53ccc32ad4" />

```
from category_encoders import BinaryEncoder

df = pd.read_csv('/content/data (1).csv')

be = BinaryEncoder()

nd = be.fit_transform(df['Ord_2'])

fb = pd.concat([df, nd], axis=1)

dfb = df.copy()

dfb
```
<img width="858" height="750" alt="image" src="https://github.com/user-attachments/assets/cbe0bead-27d6-465d-b848-71f2229fd073" />

```
from category_encoders import TargetEncoder

te = TargetEncoder()

cc = df.copy()

new = te.fit_transform(X=cc["City"], y=cc["Target"])

cc = pd.concat([cc, new], axis=1)

cc
```
<img width="987" height="727" alt="image" src="https://github.com/user-attachments/assets/93f89dae-88c7-44c9-a420-32a41f053131" />

```
df = pd.read_csv('/content/Data_to_Transform (1).csv')

df
```
<img width="1213" height="622" alt="image" src="https://github.com/user-attachments/assets/871d1305-58ac-489c-98f2-35b79d2159f9" />

```
df.skew()

```
<img width="923" height="317" alt="image" src="https://github.com/user-attachments/assets/9e360247-b01e-41a4-9c3f-4e6daa731870" />

```
import numpy as np

np.log(df["Highly Positive Skew"])

```
<img width="818" height="667" alt="image" src="https://github.com/user-attachments/assets/1e6be139-fa70-4ba1-a509-04ad191f1f8b" />

```
np.reciprocal(df["Highly Positive Skew"])

```
<img width="960" height="618" alt="image" src="https://github.com/user-attachments/assets/0e478076-e8dd-4d34-ba48-411e86a29378" />

```
np.sqrt(df["Highly Positive Skew"])

```

<img width="721" height="621" alt="image" src="https://github.com/user-attachments/assets/0007a953-6fdf-4dab-a616-918814f841a9" />

```
np.square(df["Highly Positive Skew"])
```

<img width="753" height="615" alt="image" src="https://github.com/user-attachments/assets/ff6ba9b8-6ca6-43d2-986e-32da28472f51" />

```
from scipy import stats

df["Highly Positive Skew_boxcox"], parameters = stats.boxcox(
    df["Highly Positive Skew"]
)

df.skew()
```

<img width="865" height="495" alt="image" src="https://github.com/user-attachments/assets/9f2b8a86-0e14-403b-982e-c46bc7230a85" />

```
df["Moderate Negative Skew_yeojohnson"], parameters = stats.yeojohnson(
    df["Moderate Negative Skew"]
)

df.skew()

```

<img width="1026" height="497" alt="image" src="https://github.com/user-attachments/assets/4b3ed269-b60c-443c-a8d6-4f00a2b9a79a" />

```
df["Highly Negative Skew_yeojohnson"], parameters = stats.yeojohnson(
    df["Highly Negative Skew"]
)

df.skew()

```
<img width="976" height="528" alt="image" src="https://github.com/user-attachments/assets/5c070c5f-c943-4674-8d45-82b575e34503" />

```
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import scipy.stats as stats

sm.qqplot(df["Moderate Negative Skew"],line='45')

plt.show()

```

<img width="577" height="370" alt="image" src="https://github.com/user-attachments/assets/803f3b7c-6e93-44d5-ad7c-f624e2aa9c59" />

```
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import scipy.stats as stats

sm.qqplot(df["Moderate Negative Skew"],line='45')

plt.show()
```
<img width="571" height="362" alt="image" src="https://github.com/user-attachments/assets/b236d6d7-3cea-45a1-aa80-031cb1e57629" />

```
sm.qqplot(df["Highly Negative Skew_1"], line = '45')
plt.show()

```

<img width="487" height="373" alt="image" src="https://github.com/user-attachments/assets/3c8f6fa3-6356-4917-9322-d051cf6ad485" />


# SUMMARY:

In this experiment, I used Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, SciPy and Statsmodels to analyse and transform numerical data. First, I loaded the dataset using Pandas and calculated the skewness to identify the distribution of the data. I applied different transformation methods such as Log Transformation, Reciprocal Transformation, Square Root Transformation, Square Transformation, Box-Cox Transformation and Yeo-Johnson Transformation to reduce skewness. Finally, I used QQ plots to compare the original data, reciprocal-transformed data and quantile-transformed data with a normal distribution.

# RESULT:

Thus the given data, Feature Encoding, Transformation process and save the data to a file was successfully executed.

