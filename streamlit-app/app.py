from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sn

st.set_page_config(page_title="Прогноз цены авто", layout="centered")
st.title("Оценка стоимости автомобиля")
st.write("Введите характеристики автомобиля.")

BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "car_price_pipeline.pickle", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "cars_train.csv")

artifacts = load_artifacts()
model = artifacts['model'] # Ridge 
preprocessor = artifacts['encoder']

with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input("Год выпуска", min_value=1990, max_value=2025, value=2017, step=1,
                               help="Допустимый диапазон: от 1990 до 2025 года")
        km_driven = st.number_input("Пробег (км)", min_value=0, max_value=1000000, value=50000, step=1000,
                                    help="Введите пробег от 0 до 1 000 000 км")
        mileage = st.number_input("Расход топлива (kmpl)", min_value=5.0, max_value=45.0, value=19.5, step=0.1,
                                  help="Километров на одном литре (от 5.0 до 45.0)")
        engine = st.number_input("Объём двигателя (CC)", min_value=600, max_value=5000, value=1200, step=50,
                                 help="Объём в кубических сантиметрах (от 600 до 5000 CC)")
        max_power = st.number_input("Мощность (bhp)", min_value=30.0, max_value=500.0, value=82.0, step=1.0,
                                    help="Мощность в лошадиных силах (от 30 до 500 bhp)")

    with col2:
        fuel = st.selectbox("Тип топлива", ("Petrol", "Diesel", "CNG", "LPG"))
        seller_type = st.selectbox("Тип продавца", ("Individual", "Dealer", "Trustmark Dealer"))
        transmission = st.selectbox("Коробка передач", ("Manual", "Automatic"))
        owner = st.selectbox(
            "Владелец по счёту",
            ("First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car")
        )
        seats = st.selectbox("Количество мест", (2, 4, 5, 6, 7, 8, 9, 10, 14), index=2)

    submitted = st.form_submit_button("Рассчитать стоимость")

if submitted:
    input_df = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'seats': seats
    }])

    X_processed = preprocessor.transform(input_df)
    prediction = model.predict(X_processed)

    prediction = model.predict(X_processed)[0]
    st.success(f"Прогнозируемая стоимость автомобиля: **{max(0, prediction):,.0f}**")

st.divider()

# EDA визуализация
with st.expander("Посмотреть графики разведочного анализа данных (EDA)", expanded=False):
    try:
        df_eda = load_data()

        chart_choice = st.selectbox(
            "Выберите график для отображения:",
            (
                "1. Гистограмма распределения цен (selling_price)",
                "2. Зависимость цены от мощности двигателя (max_power vs selling_price)",
                "3. Распределение цен по типу коробки передач (Boxplot)",
                "4. Средняя цена автомобиля по годам выпуска",
                "5. Матрица корреляций числовых признаков"
            )
        )

        if chart_choice.startswith("1."):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(
                df_eda["selling_price"].dropna(),
                bins=50,
                color="#2b5c8f",
                edgecolor="white",
                alpha=0.9
            )
            ax.set_title("Распределение стоимости автомобилей (selling_price)")
            ax.set_xlabel("Цена")
            ax.set_ylabel("Количество авто")
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            
            st.pyplot(fig)
            plt.close(fig)

        elif chart_choice.startswith("2."):
            fig = px.scatter(
                df_eda,
                x="max_power",
                y="selling_price",
                color="transmission",
                opacity=0.6,
                title="Зависимость цены от максимальной мощности (с разбивкой по КПП)",
                labels={"max_power": "Мощность (bhp)", "selling_price": "Цена", "transmission": "КПП"}
            )
            st.plotly_chart(fig, use_container_width=True)

        elif chart_choice.startswith("3."):
            fig = px.box(
                df_eda,
                x="transmission",
                y="selling_price",
                color="fuel",
                title="Разброс цен в зависимости от коробки передач и типа топлива",
                labels={"transmission": "Коробка передач", "selling_price": "Цена", "fuel": "Топливо"}
            )
            st.plotly_chart(fig, use_container_width=True)

        elif chart_choice.startswith("4."):
            avg_by_year = df_eda.groupby("year", as_index=False)["selling_price"].mean()
            fig = px.bar(
                avg_by_year,
                x="year",
                y="selling_price",
                title="Средняя стоимость автомобиля по году выпуска",
                labels={"year": "Год выпуска", "selling_price": "Средняя цена"},
                color_discrete_sequence=["#2e8b57"]
            )
            st.plotly_chart(fig, use_container_width=True)

        elif chart_choice.startswith("5."):
            num_df = df_eda[['year', 'selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']]
            corr = num_df.corr().round(2)
            fig = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                title="Корреляция числовых признаков"
            )
            st.plotly_chart(fig, use_container_width=True)

    except FileNotFoundError:
        st.warning("Файл 'cars_train.csv' не найден. Положите его в папку с app.py, чтобы увидеть графики EDA.")
