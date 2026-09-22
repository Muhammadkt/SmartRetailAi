import plotly.express as px

def sales_trend(df):
    fig = px.line(df, x="date", y="demand", title="Sales Trend Over Time")
    return fig

def category_distribution(df):
    fig = px.histogram(df, x='demand', 
                       title='Demand Distribution',
                       nbins=30)
    return fig

def anomaly_plot(df):
    fig = px.scatter(df, x="date", y="sales", color="anomaly")
    return fig