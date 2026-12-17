import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute  import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.linear_model import LinearRegression 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score


# load the dataset 
housing  = pd.read_csv("housing.csv")
# 2. Create a  stratifies test set
housing['income_cat'] = pd.cut(housing["median_income"],
                               bins = [0.0,1.5,3.0,4.5,6.0,np.inf],
                               labels = [1,2,3,4,5])
split = StratifiedShuffleSplit(n_splits = 1,test_size = 0.2,random_state = 42)

for train_index, test_index in split.split(housing ,housing['income_cat']):
    strat_train_set = housing.iloc[train_index].drop("income_cat",axis = 1) # we will work on this data 

    strat_test_set = housing.iloc[test_index].drop("income_cat",axis = 1) # set aside the test data

# we will work on the copy  of the training data 
housing  = strat_train_set.copy()

# separate the features and labels
housing_labels= housing["median_house_value"].copy()
housing  = housing.drop("median_house_value",axis = 1)

# print(housing,housing_labels)
#list  the categorical and numerical columns 
num_attribs = housing.drop("ocean_proximity",axis = 1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5 Lets make the pipeline 

# for numerical columns
num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy = "median")),
    ("scaler" ,StandardScaler()) 
])

# For categorical_columns
cat_pipeline =Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

# Construct whole Pipeline 
full_pipeline = ColumnTransformer([
    ("num", num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs)

])
# 6 Transform the data 
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared)
print(housing_prepared.shape)

# Train the mmodel

# Linear Regression Model 

lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels,lin_preds)
lin_rmses = -cross_val_score(lin_reg,housing_prepared,housing_labels,
                             scoring = "neg_root_mean_squared_error",cv = 10 )
print(lin_rmses)
# print(f"The root mean squared error for lin
# Tree Regression is {lin
#_rmses}")
print(pd.Series(lin_rmses).describe())

# Decision Tree MOdel 

dec_reg =DecisionTreeRegressor()
dec_reg.fit(housing_prepared,housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
# dec_rmse = root_mean_squared_error(housing_labels,dec_preds)
dec_rmses = -cross_val_score(dec_reg,housing_prepared,housing_labels,
                             scoring = "neg_root_mean_squared_error",cv = 10 )
print(dec_rmses)
# print(f"The root mean squared error for Decision Tree Regression is {dec_rmses}")
print(pd.Series(dec_rmses).describe())


# Random Forest Model
random_forest_reg =RandomForestRegressor()
random_forest_reg.fit(housing_prepared,housing_labels)
random_forest_preds = random_forest_reg.predict(housing_prepared)
random_forest_rmse = root_mean_squared_error(housing_labels,random_forest_preds)
random_forest_rmses = -cross_val_score(random_forest_reg,housing_prepared,housing_labels,
                             scoring = "neg_root_mean_squared_error",cv = 10 )
print(random_forest_rmses)
# print(f"The root mean squared error for random_forest Tree Regression is {random_forest_rmses}")
print(pd.Series(random_forest_rmses).describe())
