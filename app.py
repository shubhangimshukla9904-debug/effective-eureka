
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Silicon Commodity Risk Platform", layout="wide")

# ---------------- DATA LOADERS ----------------
@st.cache_data
def load_synthetic():
    np.random.seed(7)
    dates = pd.date_range("2016-01-01", "2026-01-01", freq="D")
    price = 2000.0
    prices=[]
    for _ in range(len(dates)):
        price *= (1 + np.random.normal(0.0002,0.01))
        prices.append(price)
    df = pd.DataFrame(index=dates)
    df["Close"]=prices
    df["Open"]=df["Close"].shift(1).fillna(df["Close"])
    df["High"]=df[["Open","Close"]].max(axis=1)*(1+np.random.rand(len(df))*0.01)
    df["Low"]=df[["Open","Close"]].min(axis=1)*(1-np.random.rand(len(df))*0.01)
    df["VIX"]=15+np.random.randn(len(df))*3
    df["DXY"]=100+np.random.randn(len(df))*2
    df["Gold"]=1800+np.random.randn(len(df))*15
    df["Silver"]=22+np.random.randn(len(df))*0.4
    df["Copper"]=4+np.random.randn(len(df))*0.05
    return df

def load_user_file(file):
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    return df

# ---------------- SIDEBAR ----------------
st.sidebar.title("Data Source")
mode = st.sidebar.radio("Choose Data Mode", ["Synthetic Demo", "Upload Real Data (CSV)"])

if mode == "Synthetic Demo":
    df = load_synthetic()
    st.sidebar.success("Using synthetic offline data")
else:
    uploaded = st.sidebar.file_uploader("Upload CSV (Date, Open, High, Low, Close + optional macro columns)")
    if uploaded is None:
        st.warning("Please upload a CSV file to proceed.")
        st.stop()
    df = load_user_file(uploaded)
    st.sidebar.success("Real data loaded")

# ---------------- FEATURES ----------------
df["ret_5"]=df["Close"].pct_change(5)
df["ret_20"]=df["Close"].pct_change(20)
df["vol_20"]=df["Close"].pct_change().rolling(20).std()
df.dropna(inplace=True)

features=[c for c in ["ret_5","ret_20","vol_20","VIX","DXY","Gold","Silver","Copper"] if c in df.columns]

# ---------------- MODEL ----------------
if len(features) >= 3:
    X=df[features]
    y=df["Close"].shift(-30).dropna()
    X=X.iloc[:-30]
    X_train,X_test,y_train,y_test=train_test_split(X,y,shuffle=False,test_size=0.2)
    model=RandomForestRegressor(n_estimators=100,random_state=42)
    model.fit(X_train,y_train)
    pred_next=model.predict(X.tail(1))[0]
else:
    pred_next = None

# ---------------- TABS ----------------
tabs=st.tabs([
    "Overview","Candlestick","Macro Correlation","VIX Impact",
    "FX & Commodities","Supply Chain","Prediction","Explainability",
    "Scenario","Reports"
])

# 1 Overview
with tabs[0]:
    st.metric("Latest Silicon Price", f"{df['Close'].iloc[-1]:.2f}")
    if pred_next:
        st.metric("Predicted 30D Price", f"{pred_next:.2f}")
    st.info("User-uploaded data is fully supported")

# 2 Candlestick
with tabs[1]:
    fig=go.Figure(data=[go.Candlestick(
        x=df.index,open=df.Open,high=df.High,low=df.Low,close=df.Close
    )])
    fig.update_layout(xaxis_rangeslider_visible=True,height=500)
    st.plotly_chart(fig,use_container_width=True)

# 3 Macro Correlation
with tabs[2]:
    macro_cols=[c for c in ["Copper","Gold","Silver","DXY"] if c in df.columns]
    if macro_cols:
        asset=st.selectbox("Compare with",macro_cols)
        st.line_chart(df["Close"].rolling(90).corr(df[asset]))
    else:
        st.warning("No macro columns available in uploaded data")

# 4 VIX Impact
with tabs[3]:
    if "VIX" in df.columns:
        st.line_chart(df["VIX"])
    else:
        st.warning("VIX column not found")

# 5 FX & Commodities
with tabs[4]:
    cols=[c for c in ["DXY","Copper","Gold"] if c in df.columns]
    if cols:
        st.line_chart(df[cols])
    else:
        st.warning("No FX/commodity columns found")

# 6 Supply Chain
with tabs[5]:
    st.table(pd.DataFrame({
        "Region":["China","India","EU"],
        "Risk Score":[0.72,0.55,0.61]
    }))

# 7 Prediction
with tabs[6]:
    if pred_next:
        trend="UP" if pred_next>df["Close"].iloc[-1] else "DOWN"
        st.success(f"30-Day Trend Prediction: {trend}")
    else:
        st.warning("Not enough features for prediction")

# 8 Explainability
with tabs[7]:
    if pred_next:
        imp=pd.Series(model.feature_importances_,index=features).sort_values()
        st.bar_chart(imp)
    else:
        st.warning("Explainability unavailable")

# 9 Scenario
with tabs[8]:
    st.slider("VIX Shock (%)",0,100,20)

# 10 Reports
with tabs[9]:
    st.download_button("Download Current Dataset",df.to_csv().encode(),"dataset.csv")
