import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
import warnings
import sys
import os

warnings.filterwarnings('ignore')

# ====================== RL IMPORTS ======================
from stable_baselines3 import PPO

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reinforcement_learning.inventory_env import InventoryEnv

st.set_page_config(page_title="Smart Retail AI Dashboard", page_icon="🛒", layout="wide")

st.title("🛒 Smart Retail AI Dashboard")
st.markdown("### Real-time Retail Intelligence with Trained PPO Agent")

# ====================== DATA LOADING ======================
@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/retail_sales10m.csv")
    df['date'] = pd.to_datetime(df['date'])
    return df

df = load_data()

# ====================== LOAD PPO MODEL ======================
@st.cache_resource
def load_rl_agent():
    try:
        model = PPO.load("reinforcement_learning/ppo_inventory")
        env = InventoryEnv()
        st.sidebar.success("✅ PPO Agent Loaded")
        return model, env
    except Exception as e:
        st.sidebar.error(f"Model load failed: {e}")
        return None, None

ppo_model, env = load_rl_agent()

# ====================== SIDEBAR ======================
st.sidebar.header("Filters")
selected_stores = st.sidebar.multiselect("Select Stores", options=df['store_id'].unique(), default=df['store_id'].unique())
selected_products = st.sidebar.multiselect("Select Products", options=df['product_id'].unique(), default=df['product_id'].unique())

date_range = st.sidebar.date_input("Date Range", value=(df['date'].min().date(), df['date'].max().date()))
forecast_days = st.sidebar.slider("Forecast Days Ahead", 7, 90, 30)

# ====================== FILTERED DATA ======================
mask = (
    df['store_id'].isin(selected_stores) &
    df['product_id'].isin(selected_products) &
    (df['date'].dt.date >= date_range[0]) &
    (df['date'].dt.date <= date_range[1])
)
filtered_df = df[mask]

# ====================== METRICS ======================
col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Total Units Sold", f"{filtered_df['sales'].sum():,}")
with col2: st.metric("Total Revenue", f"₹{(filtered_df['sales'] * filtered_df['price']).sum():,.0f}")
with col3: st.metric("Avg Price", f"₹{filtered_df['price'].mean():.1f}")
with col4: 
    promo_lift = (filtered_df[filtered_df['promotion']==1]['sales'].mean() / 
                  filtered_df[filtered_df['promotion']==0]['sales'].mean() - 1)
    st.metric("Promotion Lift", f"+{promo_lift:.1%}" if promo_lift > 0 else f"{promo_lift:.1%}")

# ====================== TABS ======================
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Sales Trends", "🏪 Store Performance", 
                                        "📦 Product Analysis", "🤖 PPO RL Agent", "🔮 Forecasting"])

with tab1:
    st.subheader("Daily Sales Trend")
    daily = filtered_df.groupby('date')['sales'].sum().reset_index()
    fig = px.line(daily, x='date', y='sales', markers=True)
    st.plotly_chart(fig, use_container_width=True)

with tab2: 
    st.subheader("Store-wise Performance")
    store_perf = filtered_df.groupby('store_id')['sales'].sum().reset_index()
    fig = px.bar(store_perf, x='store_id', y='sales', text='sales')
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top Products")
        prod = filtered_df.groupby('product_id')['sales'].sum().sort_values(ascending=False).head(10)
        st.plotly_chart(px.bar(x=prod.index, y=prod.values), use_container_width=True)
    with col_b:
        st.subheader("Promotion Impact")
        promo = filtered_df.groupby('promotion')['sales'].mean()
        fig = go.Figure([go.Bar(name='No Promo', x=[''], y=[promo.get(0,0)]),
                         go.Bar(name='With Promo', x=[''], y=[promo.get(1,0)])])
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.subheader("🤖 PPO Reinforcement Learning Agent")
    st.success("**Stable-Baselines3 PPO** — Optimized for Inventory Control")

    if ppo_model is None:
        st.error("PPO model not found. Train it using train_ppo.py first.")
    else:
        col_r1, col_r2 = st.columns([1, 1])
        
        with col_r1:
            rl_product = st.selectbox("Product ID", options=filtered_df['product_id'].unique(), key="rl_prod")
            rl_store = st.selectbox("Store ID", options=filtered_df['store_id'].unique(), key="rl_store")
            current_inventory = st.number_input("Current Inventory", min_value=0, value=45)
        
        with col_r2:
            recent_sales_7d = st.number_input("Sales Last 7 Days", min_value=0, value=28)
            promotion_active = st.checkbox("Promotion Active", value=True)

        if st.button("🚀 Get PPO Recommendation", type="primary"):
            with st.spinner("PPO Agent reasoning..."):
                # FIXED: Now using 3 features to match your InventoryEnv (shape=(3,))
                # Adjust these 3 values based on your actual env if needed
                obs = np.array([
                    current_inventory,           # Feature 1: Inventory level
                    recent_sales_7d,             # Feature 2: Recent demand
                    1.0 if promotion_active else 0.0   # Feature 3: Promotion flag
                ], dtype=np.float32)

                action, _ = ppo_model.predict(obs, deterministic=True)
                
                # Assuming action is continuous order quantity
                #recommended_order = max(10, int(action[0]) if hasattr(action, '__len__') else int(action))
                # Simply convert action to int without indexing
                #recommended_order = max(10, int(action))
                import numpy as np

# Check if action is a numpy array with multiple elements
                print(f"Type of action: {type(action)}")
                print(f"Value of action: {action}")
                if hasattr(action, 'ndim'):
                    print(f"Number of dimensions: {action.ndim}")
                print(f"Shape: {action.shape}")
                if isinstance(action, np.ndarray) and action.size > 0:
                    if action.ndim > 0:  # multi-dimensional array
                        recommended_order = max(10, int(action[0]))
                    else:  # 0-dimensional array (scalar)
                        recommended_order = max(10, int(action))
                elif hasattr(action, '__len__') and len(action) > 0:
                    recommended_order = max(10, int(action[0]))
                else:
                    recommended_order = max(10, int(action))

                st.success(f"**Recommended Order Quantity: {recommended_order} units**")

                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("Recommended Order", f"{recommended_order} units")
                with col_m2:
                    st.metric("Post-Order Inventory", f"{current_inventory + recommended_order}")
                with col_m3:
                    st.metric("Action Type", "Aggressive" if recommended_order > 80 else "Balanced")

                st.info(f"""
                **PPO Decision Insight**  
                • Inventory: {current_inventory} | Velocity: {recent_sales_7d}  
                • Promotion: {'Active' if promotion_active else 'Inactive'}  
                • Agent decided to order **{recommended_order}** units
                """)

with tab5:
    st.subheader("🔮 Dynamic Sales Forecasting")
    forecast_product = st.selectbox("Select Product", options=filtered_df['product_id'].unique(), key="fc_prod")
    forecast_store = st.selectbox("Select Store", options=filtered_df['store_id'].unique(), key="fc_store")

    forecast_data = filtered_df[
        (filtered_df['product_id'] == forecast_product) & 
        (filtered_df['store_id'] == forecast_store)
    ].groupby('date')['sales'].sum().reset_index()
    forecast_data.columns = ['ds', 'y']

    if len(forecast_data) >= 10:
        from prophet import Prophet
        with st.spinner("Training Prophet..."):
            model = Prophet(weekly_seasonality=True)
            model.fit(forecast_data)
            future = model.make_future_dataframe(periods=forecast_days)
            forecast = model.predict(future)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=forecast_data['ds'], y=forecast_data['y'], name="Actual"))
        fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], name="Forecast", line=dict(color='red')))
        st.plotly_chart(fig, use_container_width=True)

        col_f1, col_f2 = st.columns(2)
        with col_f1: st.metric("Next 7 Days", f"{forecast.iloc[-7:]['yhat'].sum():.0f} units")
        with col_f2: st.metric("Next 30 Days", f"{forecast.iloc[-30:]['yhat'].sum():.0f} units")
    else:
        st.warning("Insufficient data for forecasting.")

st.caption(f"Smart Retail AI • PPO RL Agent Integrated • {datetime.now().strftime('%Y-%m-%d %H:%M')}")