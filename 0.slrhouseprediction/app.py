import streamlit as st
import pickle
import numpy as np

# Load the saved model
model = pickle.load(open(r'D:\Gen AI& Agentic AI\Drive\Jan2026\22nd - MLR model intro & complete SLR code\21st- slr with streamlit\linear_regression_model.pkl', 'rb'))

# Set the title of the Streamlit app
st.title("House Prediction App")

# Add a brief description
st.write("This app predicts the house price based on square feet area using a simple linear regression model.")

# Add input widget for user to enter years of experience
sqft_area = st.number_input("Enter square feet :", min_value=100, max_value=2000, value=101, step=50)

# When the button is clicked, make predictions
if st.button("Predict price"):
    # Make a prediction using the trained model
    sqft_input = np.array([[sqft_area]])  # Convert the input to a 2D array for prediction
    predicted_price = model.predict(sqft_input)
    
    # Display the result
   # st.success(f"The predicted house price for {sqft_area} sq.ft** is: "
   #            f"**${predicted_price[0]:,.2f}**")
    
    st.success(
        f"💰 Estimated house price for **{sqft_area} sq.ft** is "
        f"**₹ {predicted_price[0]:,.2f}**"
    )
    
# Display information about the model
st.write("The Model: Simple Linear Regression trained on house area vs price data.")

