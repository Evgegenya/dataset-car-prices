from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch
import seaborn as sn

st.set_page_config(page_title="Прогноз цены авто", layout="centered")
st.title("Оценка стоимости автомобиля")
st.write("#### **Введите характеристики автомобиля:**")

BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "car_price_pipeline.pickle", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "cars_train.csv")

df_eda = load_data()

artifacts = load_artifacts()
model = artifacts['model'] # Ridge 
preprocessor = artifacts['encoder']

raw_names = [
    name.replace("cat__", "").replace("num__", "")
    for name in preprocessor.get_feature_names_out()
]

rename_map = {
    "max_power": "Мощность двигателя",
    "year": "Год выпуска",
    "km_driven": "Пробег",
    "engine": "Объём двигателя",
    "mileage": "Расход топлива",
    "transmission_Manual": "Механическая КПП",
    "fuel_Diesel": "Дизельное топливо",
    "fuel_Petrol": "Бензин",
    "fuel_LPG": "Газ (LPG)",
    "seller_type_Individual": "Частный продавец",
    "seller_type_Trustmark Dealer": "Сертифицированный дилер",
    "owner_Second Owner": "Второй владелец",
    "owner_Third Owner": "Третий владелец",
    "owner_Fourth & Above Owner": "4 и более владельцев",
    "owner_Test Drive Car": "Тест-драйв авто"
}
clean_names = [rename_map.get(n, n.replace("seats_", "Мест: ")) for n in raw_names]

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
    prediction = model.predict(X_processed)[0]

    min_price = float(df_eda["selling_price"].min())
    st.success(f"Прогнозируемая стоимость автомобиля: **{max(min_price, prediction):,.0f}**")

    # --- График «Драйверы цены» ---
    contributions = (X_processed.ravel() * model.coef_.ravel())
    
    contrib_df = pd.DataFrame({
        "Признак": clean_names,
        "Вклад": contributions
    })

    # Оставляем только активные признаки этого авто и берем топ-7 главных
    contrib_df = contrib_df[contrib_df["Вклад"].abs() > 1]
    top_contrib = contrib_df.reindex(
        contrib_df["Вклад"].abs().sort_values(ascending=False).index
    ).head(7).sort_values(by="Вклад", ascending=True)

    sn.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = ["#2e8b57" if val < 0 else "#d9534f" for val in top_contrib["Вклад"]]


    ax.barh(top_contrib["Признак"], top_contrib["Вклад"], color=colors, height=0.6)
    ax.axvline(0, color="#333333", linewidth=1)

    legend_elements = [
        Patch(facecolor="#2e8b57", label="Зелёный — снижает цену"),
        Patch(facecolor="#d9534f", label="Красный — повышает цену")
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.9
    )

    formatter = FuncFormatter(lambda x, pos: f"{int(x):+,}".replace(",", " "))
    ax.xaxis.set_major_formatter(formatter)

    ax.set_title("Что больше всего повлияло на цену этого автомобиля", fontsize=11, pad=10)
    ax.set_xlabel("Вклад признака в прогноз стоимости")
    sn.despine(left=True)

    st.pyplot(fig)
    plt.close(fig)
    
st.divider()

# Коэффициенты модели
with st.expander("Посмотреть веса (коэффициенты) модели (Ridge)", expanded=False):
    weights_df = pd.DataFrame({
        "Признак": clean_names,
        "Вес": model.coef_.ravel()
    })
    weights_df = weights_df.reindex(
        weights_df["Вес"].abs().sort_values(ascending=True).index
    )

    sn.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 9)) #8.5, 6.5

    colors = ["#2e8b57" if w < 0 else "#d9534f" for w in weights_df["Вес"]]
    bars = ax.barh(weights_df["Признак"], weights_df["Вес"], color=colors, height=0.65)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.margins(x=0.18, y=0.06)

    labels = [f"{int(round(w)):+,}".replace(",", " ") for w in weights_df["Вес"]]
    ax.bar_label(bars, labels=labels, padding=5, fontsize=8.5, color="#222222")

    legend_elements = [
        Patch(facecolor="#d9534f", label="Положительный вес (повышает цену)"),
        Patch(facecolor="#2e8b57", label="Отрицательный вес (снижает цену)")
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.9
    )

    formatter = FuncFormatter(lambda x, pos: f"{int(x):+,}".replace(",", " "))
    ax.xaxis.set_major_formatter(formatter)

    ax.set_title("Глобальные веса (коэффициенты) модели Ridge", fontsize=12, pad=12)
    ax.set_xlabel("Значение коэффициента (влияние на цену)")
    sn.despine(left=True)

    st.pyplot(fig)
    plt.close(fig)

# EDA визуализация
with st.expander("Посмотреть графики разведочного анализа данных (EDA)", expanded=False):
    try:
        df_eda = load_data()

        chart_choice = st.selectbox(
            "Выберите график для отображения:",
            (
                "1. Зависимость цены от других параметров",
                "2. Распределение автомобилей по ценовым диапазонам",
                "3. Средняя стоимость автомобиля по году выпуска",
                "4. Корреляция числовых параметров",
                "5. Распределение цен"
            )
        )

        if chart_choice.startswith("1."):
            features_map = {
                "Максимальная мощность (max_power)": "max_power",
                "Год выпуска (year)": "year",
                "Пробег (km_driven)": "km_driven",
                "Объем двигателя (engine)": "engine",
                "Расход топлива (mileage)": "mileage",
                "Коробка передач (transmission)": "transmission",
                "Тип топлива (fuel)": "fuel",
                "Количество владельцев (owner)": "owner",
                "Количество мест (seats)": "seats"
            }

            available_features = {k: v for k, v in features_map.items() if v in df_eda.columns}

            col1, col2 = st.columns([2, 1])
            with col1:
                selected_label = st.selectbox(
                    "Выберите признак, чтобы посмотреть его влияние на цену:",
                    list(available_features.keys())
                )
            with col2:
                split_by_trans = st.checkbox(
                    "Разделить по КПП",
                    value=True,
                    help="КПП — коробка переключения передач (механическая или автоматическая)"
                )
            feature_col = available_features[selected_label]
            plot_df = df_eda.dropna(subset=[feature_col, "selling_price"])

            sn.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            formatter = FuncFormatter(lambda x, pos: f"{int(x):,}".replace(",", " "))

            is_numeric = pd.api.types.is_numeric_dtype(plot_df[feature_col]) and plot_df[feature_col].nunique() > 15

            if is_numeric:
                if split_by_trans and "transmission" in plot_df.columns:
                    sn.scatterplot(
                        data=plot_df, x=feature_col, y="selling_price",
                        hue="transmission", alpha=0.55, palette="Set1", ax=ax
                    )
                else:
                    sn.regplot(
                        data=plot_df, x=feature_col, y="selling_price",
                        scatter_kws={"alpha": 0.4, "color": "#2b5c8f"},
                        line_kws={"color": "#d9534f", "linewidth": 2},
                        ax=ax
                    )
                ax.xaxis.set_major_formatter(formatter)
            else:
                hue_col = "transmission" if (split_by_trans and "transmission" in plot_df.columns and feature_col != "transmission") else None
                sn.boxplot(
                    data=plot_df, x=feature_col, y="selling_price",
                    hue=hue_col, palette="Set2", ax=ax
                )
                plt.xticks(rotation=20)

            ax.set_title(f"Зависимость цены от признака: {selected_label}", fontsize=12, pad=12)
            ax.set_xlabel(selected_label)
            ax.set_ylabel("Цена автомобиля")
            ax.yaxis.set_major_formatter(formatter)
            sn.despine()

            st.pyplot(fig)
            plt.close(fig)

        elif chart_choice.startswith("2."):
            bins = [0, 300_000, 600_000, 1_000_000, 2_000_000, float("inf")]
            labels = [
                "До 300 тыс.",
                "300 – 600 тыс.",
                "600 тыс. – 1 млн",
                "1 – 2 млн",
                "Более 2 млн"
            ]

            price_bins = pd.cut(df_eda["selling_price"].dropna(), bins=bins, labels=labels)
            counts = price_bins.value_counts().reindex(labels)

            fig, ax = plt.subplots(figsize=(7.5, 5))
            colors = sn.color_palette("Set2", len(labels))

            wedges, texts, autotexts = ax.pie(
                counts,
                labels=counts.index,
                autopct="%1.1f%%",
                startangle=140,
                pctdistance=0.78,
                colors=colors,
                wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2}
            )

            for autotext in autotexts:
                autotext.set_color("#222222")
                autotext.set_fontsize(10)
                autotext.set_weight("bold")

            ax.set_title("Распределение автомобилей по ценовым диапазонам", fontsize=12, pad=15)
            st.pyplot(fig)
            plt.close(fig)

        elif chart_choice.startswith("3."):
            sn.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(9, 4.8))
            formatter = FuncFormatter(lambda x, pos: f"{int(x):,}".replace(",", " "))

            sn.barplot(
                data=df_eda,
                x="year",
                y="selling_price",
                estimator="mean",
                errorbar=None,  # убирает черные вертикальные палочки доверительного интервала
                color="#2e8b57",
                ax=ax
            )

            ax.set_title("Средняя стоимость автомобиля по году выпуска", fontsize=12, pad=12)
            ax.set_xlabel("Год выпуска")
            ax.set_ylabel("Средняя цена")
            ax.yaxis.set_major_formatter(formatter)

            plt.xticks(rotation=45)
            sn.despine()

            st.pyplot(fig)
            plt.close(fig)

        elif chart_choice.startswith("4."):
            num_cols = ['selling_price', 'year', 'km_driven', 'mileage', 'engine', 'max_power']
            num_cols = [c for c in num_cols if c in df_eda.columns]

            corr_matrix = df_eda[num_cols].corr()

            # Скрываем верхний дублирующий треугольник
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

            sn.set_theme(style="white")
            fig, ax = plt.subplots(figsize=(8, 6))

            sn.heatmap(
                corr_matrix,
                mask=mask,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                center=0,
                square=True,
                linewidths=0.6,
                cbar_kws={"shrink": 0.8},
                annot_kws={"size": 10},
                ax=ax
            )

            ax.set_title("Матрица корреляций числовых признаков", fontsize=13, pad=15)
            plt.xticks(rotation=30, ha="right")
            plt.yticks(rotation=0)

            st.pyplot(fig)
            plt.close(fig)

        elif chart_choice.startswith("5."):
            sn.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(9, 4.8))
            formatter = FuncFormatter(lambda x, pos: f"{int(x):,}".replace(",", " "))

            sn.histplot(
                data=df_eda,
                x="selling_price",
                bins=50,
                kde=True,
                color="#4C72B0",
                edgecolor="white",
                alpha=0.6,
                ax=ax,
            )

            mean_val = df_eda["selling_price"].mean()
            median_val = df_eda["selling_price"].median()
            ax.axvline(
                mean_val,
                color="#DD8452",
                linestyle="--",
                linewidth=1.5,
                label=f"Среднее: {int(mean_val):,}".replace(",", " "),
            )
            ax.axvline(
                median_val,
                color="#55A868",
                linestyle="-",
                linewidth=1.5,
                label=f"Медиана: {int(median_val):,}".replace(",", " "),
            )

            ax.xaxis.set_major_formatter(formatter)
            ax.set_title("Распределение цен", pad=12)
            ax.set_xlabel("Цена")
            ax.set_ylabel("Количество автомобилей")
            ax.legend()
            plt.xticks(rotation=30)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            
    except FileNotFoundError:
        st.warning("Файл 'cars_train.csv' не найден. Положите его в папку с app.py, чтобы увидеть графики EDA.")
