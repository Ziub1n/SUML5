import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

DATA_FILE = Path(__file__).parent / "data" / "10_points.csv"

if "df" not in st.session_state:
    st.session_state.df = pd.read_csv(DATA_FILE)


def get_model():
    df = st.session_state.df
    model = LinearRegression()
    model.fit(df[["x"]].values, df["y"].values)
    return model


st.title("Linear Regression ML")

# --- Predykcja ---
st.header("Predykcja")
x_pred = st.number_input("Podaj wartość X:", value=5.0, key="x_pred")
if st.button("Przewiduj Y"):
    model = get_model()
    y_pred = float(model.predict(np.array([[x_pred]]))[0])
    st.success(f"Przewidywane Y = **{y_pred:.4f}**")

st.divider()

# --- Dotrenowanie modelu ---
st.header("Dodaj punkt treningowy")
col1, col2 = st.columns(2)
with col1:
    x_train = st.number_input("X:", value=11.0, key="x_train")
with col2:
    y_train = st.number_input("Y:", value=21.0, key="y_train")

if st.button("Dodaj punkt i dotrenuj model"):
    new_row = pd.DataFrame({"x": [x_train], "y": [y_train]})
    st.session_state.df = pd.concat([st.session_state.df, new_row], ignore_index=True)
    st.success(f"Dodano punkt ({x_train}, {y_train}) i dotrenowano model!")
    st.rerun()

st.divider()

# --- Dane i wizualizacja ---
st.header("Dane treningowe i regresja")

df = st.session_state.df
model = get_model()
slope = float(model.coef_[0])
intercept = float(model.intercept_)

st.subheader("Tabela danych")
st.dataframe(df, use_container_width=True)

st.subheader("Wykres regresji liniowej")
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["x"], df["y"], color="steelblue", zorder=5, label="Punkty danych")
x_line = np.linspace(df["x"].min(), df["x"].max(), 200)
y_line = slope * x_line + intercept
ax.plot(x_line, y_line, color="red", linewidth=2,
        label=f"y = {slope:.3f}x + {intercept:.3f}")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.legend()
ax.set_title("Regresja liniowa")
ax.grid(True, linestyle="--", alpha=0.5)
st.pyplot(fig)

st.caption(f"Parametry modelu: nachylenie = {slope:.4f}, wyraz wolny = {intercept:.4f}")
