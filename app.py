# app_sarima_5tabs_login.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ==============================
# LOGIN
# ==============================
def login():
    st.title("🔒 Login")
    st.markdown("Ingresa usuario y contraseña para acceder a la app")

    username = st.text_input("Usuario")
    password = st.text_input("Contraseña", type="password")
    login_button = st.button("Entrar")

    if login_button:
        if username == "admin" and password == "admin":
            st.session_state["logged_in"] = True
        else:
            st.error("Usuario o contraseña incorrectos")

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login()
    st.stop()  # detiene la app hasta que se loguee

# ==============================
# CONFIGURACIÓN DE LA APP
# ==============================
st.set_page_config(page_title="Predicción Ventas SARIMA", page_icon="📊", layout="wide")
st.title("📊 Predicción de Ventas con SARIMA")
st.markdown("Entrenamiento hasta junio 2025 y validación julio 2025")

# ==============================
# CARGA DE DATOS
# ==============================
uploaded_file = st.file_uploader("📂 Sube archivo de ventas (Excel)", type=["xlsx"])
with st.spinner("Cargando datos..."):
    if uploaded_file:
        df_hist = pd.read_excel(uploaded_file)
    else:
        df_hist = pd.read_excel("ventas_raw.xlsx")  # respaldo local

df_hist = df_hist[["Fecha Emisión", "Importe Final", "Doc. Auxiliar", "Razón Social"]].copy()
df_hist["Fecha Emisión"] = pd.to_datetime(df_hist["Fecha Emisión"])

# ==============================
# AGREGACIÓN DIARIA Y LIMPIEZA
# ==============================
df_sum = df_hist.groupby("Fecha Emisión", as_index=False)["Importe Final"].sum()
full_range = pd.date_range(df_sum["Fecha Emisión"].min(), df_sum["Fecha Emisión"].max(), freq="D")
df_sum = df_sum.set_index("Fecha Emisión").reindex(full_range).fillna(0).rename_axis("Fecha").reset_index()

# Media móvil para reemplazar ceros
df_sum["Importe Final"] = df_sum["Importe Final"].replace(0, np.nan)
df_sum["Importe Final"] = df_sum["Importe Final"].fillna(df_sum["Importe Final"].rolling(7, min_periods=1).mean())
df_sum["Importe Final"] = df_sum["Importe Final"].fillna(method="bfill").fillna(method="ffill")

# ==============================
# SPLIT TRAIN / TEST
# ==============================
train_end_date = "2025-06-30"
train = df_sum[df_sum["Fecha"] <= train_end_date].set_index("Fecha")["Importe Final"]
test = df_sum[(df_sum["Fecha"] > train_end_date) & (df_sum["Fecha"] <= "2025-07-31")].set_index("Fecha")["Importe Final"]

st.write(f"Train periods: {len(train)}, Test periods: {len(test)}")

# ==============================
# ENTRENAR SARIMA
# ==============================
p,d,q = 3,1,2
P,D,Q,m = 1,0,0,14

with st.spinner("Entrenando SARIMA..."):
    model = SARIMAX(train,
                    order=(p,d,q),
                    seasonal_order=(P,D,Q,m),
                    enforce_stationarity=False,
                    enforce_invertibility=False)
    model_fit = model.fit(disp=False)

# ==============================
# PREDICCIÓN TEST
# ==============================
n_test = len(test)
forecast_test = model_fit.get_forecast(steps=n_test)
pred_test = forecast_test.predicted_mean
pred_ci = forecast_test.conf_int()
pred_test.index = test.index

# ==============================
# MÉTRICAS
# ==============================
rmse = mean_squared_error(test.values, pred_test.values)**0.5
mask_nonzero = test != 0
mape = (abs((test[mask_nonzero] - pred_test[mask_nonzero]) / test[mask_nonzero])).mean() * 100

# ==============================
# FORECAST FUTURO
# ==============================
forecast_horizon = st.slider("Selecciona horizonte de predicción futuro (días):", min_value=7, max_value=30, value=14)
forecast_future = model_fit.get_forecast(steps=forecast_horizon)
forecast_mean = forecast_future.predicted_mean
forecast_ci = forecast_future.conf_int()
fechas_forecast = pd.date_range(test.index[-1] + pd.Timedelta(days=1), periods=forecast_horizon)
df_forecast = pd.DataFrame({
    "Fecha": fechas_forecast,
    "Predicción": forecast_mean,
    "LI": forecast_ci.iloc[:,0],
    "LS": forecast_ci.iloc[:,1]
})

# ==============================
# PESTAÑAS STREAMLIT
# ==============================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Dashboard",
    "📊 Tabla de Predicciones",
    "📉 Evaluación del Modelo",
    "👥 Análisis por Clientes",
    "📆 Estacionalidad y Tendencias"
])

# ------------------------------
# TAB 1: Dashboard
# ------------------------------
with tab1:
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(train.index, train.values, label="Train (hasta junio)", marker="o")
    ax.plot(test.index, test.values, label="Test (julio)", color="black", linewidth=1.2)
    ax.plot(pred_test.index, pred_test.values, label="Predicción Test", color="red")
    ax.plot(df_forecast["Fecha"], df_forecast["Predicción"], label="Forecast Futuro", color="magenta")
    ax.fill_between(df_forecast["Fecha"], df_forecast["LI"], df_forecast["LS"], color="pink", alpha=0.3)
    ax.set_title("SARIMA: Entrenamiento hasta junio 2025 + Test Julio + Forecast Futuro")
    ax.set_ylabel("Ventas (S/)")
    ax.legend()
    st.pyplot(fig)

# ------------------------------
# TAB 2: Tabla de Predicciones
# ------------------------------
with tab2:
    st.dataframe(df_forecast[["Fecha", "Predicción"]], use_container_width=True)
    # Descargar forecast
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_forecast[["Fecha","Predicción"]].to_excel(writer, index=False, sheet_name="Forecast")
    st.download_button("⬇️ Descargar forecast", data=output.getvalue(),
                       file_name="forecast_sarima.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ------------------------------
# TAB 3: Evaluación del Modelo (agrupado semanalmente)
# ------------------------------
with tab3:
    # Agrupar por semana (promedio de ventas)
    df_test_weekly = test.resample('W-SUN').sum()  # suma semanal, cambia a 'mean' si prefieres promedio
    df_pred_weekly = pred_test.resample('W-SUN').sum()

    # Recalcular métricas semanales
    rmse_weekly = mean_squared_error(df_test_weekly.values, df_pred_weekly.values)**0.5
    mask_nonzero_weekly = df_test_weekly != 0
    mape_weekly = (abs((df_test_weekly[mask_nonzero_weekly] - df_pred_weekly[mask_nonzero_weekly]) / df_test_weekly[mask_nonzero_weekly])).mean() * 100

    # Mostrar métricas
    col1, col2 = st.columns(2)
    col1.metric("📏 RMSE Semanal (julio 2025)", f"{rmse_weekly:.2f}")
    col2.metric("📐 MAPE Semanal (julio 2025)", f"{mape_weekly:.2f} %")

    # Gráfico semanal
    fig_eval, ax_eval = plt.subplots(figsize=(10,4))
    ax_eval.plot(df_test_weekly.index, df_test_weekly.values, label="Real Semanal", marker="o")
    ax_eval.plot(df_pred_weekly.index, df_pred_weekly.values, label="Predicción Semanal", marker="x")
    ax_eval.set_title("Evaluación Semanal del Modelo (Julio 2025)")
    ax_eval.set_ylabel("Ventas S/")
    ax_eval.set_xlabel("Semana")
    ax_eval.legend()
    st.pyplot(fig_eval)


# ------------------------------
# TAB 4: Análisis por Clientes
# ------------------------------
with tab4:
    st.subheader("📊 Análisis de Clientes (BI)")

    total_ventas = df_hist.groupby("Razón Social")["Importe Final"].sum().sum()
    num_clientes = df_hist["Razón Social"].nunique()
    ticket_promedio = df_hist["Importe Final"].sum() / df_hist.shape[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Total Ventas", f"S/ {total_ventas:,.0f}")
    col2.metric("👥 Número de Clientes", f"{num_clientes}")
    col3.metric("🧾 Ticket Promedio", f"S/ {ticket_promedio:,.2f}")

    top_clientes = df_hist.groupby(["Doc. Auxiliar", "Razón Social"])["Importe Final"].sum().sort_values(ascending=False).head(10).reset_index()
    st.markdown("### 🏆 Top 10 Clientes por Ventas")
    st.dataframe(top_clientes, use_container_width=True, height=300)

    cliente_seleccionado = st.selectbox("Selecciona un cliente para ver su evolución", top_clientes["Razón Social"].unique())
    df_cliente = df_hist[df_hist["Razón Social"] == cliente_seleccionado].sort_values("Fecha Emisión")

    st.markdown(f"### 📈 Evolución de ventas: {cliente_seleccionado}")
    fig_cliente, ax_cliente = plt.subplots(figsize=(10,4))
    ax_cliente.plot(df_cliente["Fecha Emisión"], df_cliente["Importe Final"], marker="o", color="tab:blue")
    ax_cliente.set_xlabel("Fecha")
    ax_cliente.set_ylabel("Ventas (S/)")
    ax_cliente.set_title(f"Ventas Diarias de {cliente_seleccionado}")
    st.pyplot(fig_cliente)

# ------------------------------
# TAB 5: Estacionalidad y Tendencias
# ------------------------------
with tab5:
    df_sum["Semana"] = df_sum["Fecha"].dt.isocalendar().week
    weekly_avg = df_sum.groupby("Semana")["Importe Final"].mean().reset_index()
    fig_season, ax_season = plt.subplots(figsize=(10,5))
    ax_season.plot(weekly_avg["Semana"], weekly_avg["Importe Final"], marker="o", color="green")
    ax_season.set_title("Promedio de ventas por semana (tendencia estacional)")
    ax_season.set_xlabel("Semana")
    ax_season.set_ylabel("Ventas (S/)")
    st.pyplot(fig_season)
