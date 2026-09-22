# dashboard/components/anomalies.py
import torch
import streamlit as st
import numpy as np
import pandas as pd
from services.model_loader import load_dl_model
from services.data_loader import load_processed_data

def show_dl():
    st.header("🧠 Deep Learning Forecast")
    
    # Load model and data
    model = load_dl_model()
    df = load_processed_data()
    
    # Check if data loaded successfully
    if df is None or len(df) == 0:
        st.warning("⚠️ No data available. Using sample data for demonstration.")
        df = create_sample_data()
    
    # Display data info for debugging
    st.info(f"📊 Data loaded with {len(df)} rows and columns: {list(df.columns)}")
    
    # Check for target column (sales/demand)
    target_col = None
    possible_targets = ['sales', 'demand', 'target', 'Sales', 'Demand', 'quantity']
    
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        st.error(f"❌ No target column found. Available columns: {list(df.columns)}")
        st.info("💡 Using fallback prediction method...")
        show_fallback_forecast(df)
        return
    
    try:
        # Prepare features (exclude target and non-numeric columns)
        exclude_cols = [target_col, 'date', 'timestamp', 'store_id', 'product_id', 'category']
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        if len(feature_cols) == 0:
            st.warning("⚠️ No numeric features found. Using index as feature.")
            X = np.arange(len(df)).reshape(-1, 1)
        else:
            X = df[feature_cols].values
        
        # Make predictions
        with st.spinner("Making deep learning predictions..."):
            # Convert to tensor
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
            # Handle different input sizes
            if hasattr(model, 'predict'):
                preds = model.predict(X_tensor).detach().numpy()
            else:
                preds = model(X_tensor).detach().numpy()
            
            # Flatten if needed
            if len(preds.shape) > 1:
                preds = preds.flatten()
        
        # Add predictions to dataframe
        df["dl_prediction"] = preds[:len(df)]
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Prediction", f"${df['dl_prediction'].mean():,.2f}")
        with col2:
            st.metric("Max Prediction", f"${df['dl_prediction'].max():,.2f}")
        with col3:
            st.metric("Min Prediction", f"${df['dl_prediction'].min():,.2f}")
        
        # Show comparison chart if actual values exist
        st.subheader("📈 Deep Learning Forecast vs Actual")
        
        if target_col in df.columns:
            # Create comparison chart
            chart_data = pd.DataFrame({
                'Actual': df[target_col].values[:100],
                'DL Prediction': df['dl_prediction'].values[:100]
            })
            st.line_chart(chart_data)
            
            # Calculate error metrics
            mae = np.mean(np.abs(df[target_col].values - df['dl_prediction'].values))
            mape = np.mean(np.abs((df[target_col].values - df['dl_prediction'].values) / df[target_col].values)) * 100
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Absolute Error", f"${mae:.2f}")
            with col2:
                st.metric("Mean Absolute Percentage Error", f"{mape:.1f}%")
        else:
            # Just show predictions
            st.line_chart(df['dl_prediction'].head(100))
            st.info("ℹ️ Showing only predictions (actual values not available)")
        
        # Show prediction table
        with st.expander("📋 View Prediction Details"):
            display_cols = ['dl_prediction']
            if target_col in df.columns:
                display_cols.insert(0, target_col)
            
            # Add date if available
            if 'date' in df.columns:
                display_cols.insert(0, 'date')
            
            st.dataframe(df[display_cols].head(20))
        
        # Download button
        csv = df[['dl_prediction']].to_csv(index=False)
        st.download_button(
            label="📥 Download Predictions",
            data=csv,
            file_name="dl_predictions.csv",
            mime="text/csv"
        )
        
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.exception(e)
        show_fallback_forecast(df)

def show_fallback_forecast(df):
    """Fallback forecast when DL model fails"""
    st.warning("⚠️ Using statistical forecast (ARIMA-style)")
    
    # Simple moving average forecast
    if 'sales' in df.columns:
        target = 'sales'
    elif 'demand' in df.columns:
        target = 'demand'
    else:
        # Create dummy target
        target = 'value'
        df[target] = np.random.randint(100, 1000, len(df))
    
    # Calculate moving average
    df['forecast'] = df[target].rolling(window=7, min_periods=1).mean()
    
    # Display
    st.subheader("📊 Statistical Forecast (Moving Average)")
    
    chart_data = pd.DataFrame({
        'Actual': df[target].head(100),
        'Forecast': df['forecast'].head(100)
    })
    st.line_chart(chart_data)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Next Period Forecast", f"${df['forecast'].iloc[-1]:,.2f}")
    with col2:
        st.metric("7-Day Average", f"${df['forecast'].tail(7).mean():,.2f}")
    with col3:
        trend = "📈 Upward" if df['forecast'].iloc[-1] > df['forecast'].iloc[-7] else "📉 Downward"
        st.metric("Trend", trend)
    
    st.info("💡 For better predictions, ensure your data has a 'sales' or 'demand' column")

def create_sample_data():
    """Create sample data for demonstration"""
    dates = pd.date_range(start='2024-01-01', periods=100, freq='D')
    
    # Create realistic sales pattern with trend and seasonality
    trend = np.linspace(100, 200, 100)
    seasonality = 50 * np.sin(np.linspace(0, 4*np.pi, 100))
    noise = np.random.normal(0, 20, 100)
    
    sales = trend + seasonality + noise
    
    df = pd.DataFrame({
        'date': dates,
        'sales': sales,
        'demand': sales * np.random.uniform(0.8, 1.2, 100),
        'price': np.random.uniform(10, 100, 100),
        'advertising': np.random.uniform(100, 1000, 100),
        'day_of_week': dates.dayofweek,
        'month': dates.month,
    })
    
    return df