# Data

The dataset is not redistributed in this repository. Download it from Mendeley Data:

* *DiaBD: A Diabetes Dataset for Enhanced Risk Analysis and Research in Bangladesh*
* DOI: 10.17632/m8cgwxs9s6 (https://data.mendeley.com/datasets/m8cgwxs9s6/2)

Save the CSV as `data/DiaBD_A.csv`.

Expected columns (15):

`age, gender, pulse_rate, systolic_bp, diastolic_bp, glucose, height, weight, bmi, family_diabetes, hypertensive,
family_hypertension, cardiovascular_disease, stroke, diabetic`

Expected content: 5,288 rows, no missing values, `diabetic` = Yes/No (342 Yes), `cardiovascular_disease` = 0/1
(60 positive), glucose in mmol/L. `diabetic` and `cardiovascular_disease` are the outcome labels and are never used
as predictors.

Collection protocol (from the data descriptor): records were collected in Bangladesh by trained community health
workers using a standard health kit (height and weight scales, sphygmomanometer, glucometer, pulse oximeter) and a
mobile application; glucose was measured at a random time; diabetes status was assigned by three independent
physician teams (two-of-three agreement).
