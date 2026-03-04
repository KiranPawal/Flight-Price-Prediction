import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from clean import target,inputs

print(inputs.head())
inputs = pd.get_dummies(inputs, 
                    columns=[
                        'airline',
                        'source_city',
                        'destination_city',
                        'departure_time',
                        'arrival_time',
                        'class'
                    ],
                    drop_first=True)


#inputs['class'] = inputs['class'].map({'Economy': 0,'Business': 1})


print(inputs.head())
print(inputs.columns)

