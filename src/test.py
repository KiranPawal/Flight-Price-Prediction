import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from encoding import target,inputs
from model import model,model2

print(inputs)
print(target)

import pandas as pd

# 1️⃣ Create new input data
new_data = pd.DataFrame([{
    'airline': 'Vistara',
    'source_city': 'Chennai',
    'departure_time': 'Early_Morning',
    'arrival_time': 'Night',
    'destination_city': 'Hyderabad',
    'class': 'Business'
}])

# 2️⃣ Convert categorical data into dummy variables
new_data = pd.get_dummies(new_data)

# 3️⃣ Match columns with training data
new_data = new_data.reindex(columns=inputs.columns, fill_value=0)

# 4️⃣ Predict price
predicted_price = model2.predict(new_data)

# 5️⃣ Print result
print("Predicted Price:", predicted_price[0])


import pickle

# Save model
with open("flight_price_model.pkl", "wb") as f:
    pickle.dump(model2, f)

# Save column names (VERY IMPORTANT)
with open("model_columns.pkl", "wb") as f:
    pickle.dump(inputs.columns, f)
