import streamlit as st
from services.model_loader import load_rl_model

def show_rl():
    st.header("🎯 RL Recommendations")

    agent = load_rl_model()

    state = st.number_input("Enter State (example: inventory level)", value=10)

    action = agent.predict([state])

    st.success(f"Recommended Action: {action}")