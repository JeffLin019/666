
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(
    page_title="飯店訂單取消預測模型",
    layout="wide"
)

DATA_PATH = Path(__file__).parent / "hotel_bookings_cleaned.csv"
MODEL_PATH = Path(__file__).parent / "naive_bayes_model.joblib"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()

label_map = {0: "已入住 / 未取消", 1: "取消"}

st.title("飯店訂單取消預測模型")
st.caption("使用 Hotel Booking Dataset 與 Gaussian Naive Bayes 建立訂單是否取消之預測模型。")

required_cols = list(model.feature_names_in_)

col1, col2, col3, col4 = st.columns(4)
col1.metric("資料筆數", f"{len(df):,}")
col2.metric("取消率", f"{df['is_canceled'].mean():.2%}")
col3.metric("平均提前預訂天數", f"{df['lead_time'].mean():.1f}")
col4.metric("平均 ADR", f"{df['adr'].mean():.2f}")

st.subheader("探索性資料分析")
eda1, eda2 = st.columns(2)

with eda1:
    fig = px.histogram(
        df,
        x="lead_time",
        color=df["is_canceled"].map(label_map),
        nbins=60,
        title="提前預訂天數分布"
    )
    st.plotly_chart(fig, use_container_width=True)

with eda2:
    cancel_by_segment = (
        df.groupby("market_segment")["is_canceled"]
        .mean()
        .reset_index()
        .sort_values("is_canceled", ascending=False)
    )
    fig = px.bar(
        cancel_by_segment,
        x="market_segment",
        y="is_canceled",
        title="不同市場區隔取消率"
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("單筆訂單預測")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        hotel = st.selectbox("飯店類型 hotel", sorted(df["hotel"].dropna().unique()))
        lead_time = st.number_input("提前預訂天數 lead_time", min_value=0, max_value=800, value=90)
        arrival_date_year = st.selectbox("入住年份", sorted(df["arrival_date_year"].dropna().unique()))
        arrival_date_month = st.selectbox("入住月份", sorted(df["arrival_date_month"].dropna().unique()))
        arrival_date_week_number = st.number_input("入住週別", min_value=1, max_value=53, value=25)
        arrival_date_day_of_month = st.number_input("入住日期", min_value=1, max_value=31, value=15)

    with c2:
        stays_in_weekend_nights = st.number_input("週末住宿晚數", min_value=0, max_value=20, value=1)
        stays_in_week_nights = st.number_input("平日住宿晚數", min_value=0, max_value=50, value=2)
        adults = st.number_input("成人數", min_value=0, max_value=10, value=2)
        children = st.number_input("兒童數", min_value=0, max_value=10, value=0)
        babies = st.number_input("嬰兒數", min_value=0, max_value=10, value=0)
        adr = st.number_input("ADR 每日平均房價", min_value=0.0, max_value=1000.0, value=100.0)

    with c3:
        meal = st.selectbox("餐食 meal", sorted(df["meal"].dropna().unique()))
        country = st.selectbox("國家 country", sorted(df["country"].dropna().unique()))
        market_segment = st.selectbox("市場區隔 market_segment", sorted(df["market_segment"].dropna().unique()))
        distribution_channel = st.selectbox("銷售通路 distribution_channel", sorted(df["distribution_channel"].dropna().unique()))
        deposit_type = st.selectbox("訂金類型 deposit_type", sorted(df["deposit_type"].dropna().unique()))
        customer_type = st.selectbox("顧客類型 customer_type", sorted(df["customer_type"].dropna().unique()))

    c4, c5, c6 = st.columns(3)

    with c4:
        is_repeated_guest = st.selectbox("是否為回頭客", [0, 1])
        previous_cancellations = st.number_input("過去取消次數", min_value=0, max_value=30, value=0)
        previous_bookings_not_canceled = st.number_input("過去未取消訂單數", min_value=0, max_value=100, value=0)

    with c5:
        reserved_room_type = st.selectbox("預訂房型", sorted(df["reserved_room_type"].dropna().unique()))
        assigned_room_type = st.selectbox("實際分配房型", sorted(df["assigned_room_type"].dropna().unique()))
        booking_changes = st.number_input("訂單修改次數", min_value=0, max_value=30, value=0)

    with c6:
        agent = st.number_input("agent 代碼", min_value=0.0, value=0.0)
        company = st.number_input("company 代碼", min_value=0.0, value=0.0)
        days_in_waiting_list = st.number_input("等待名單天數", min_value=0, max_value=500, value=0)
        required_car_parking_spaces = st.number_input("停車位需求數", min_value=0, max_value=10, value=0)
        total_of_special_requests = st.number_input("特殊需求數", min_value=0, max_value=10, value=0)

    submitted = st.form_submit_button("開始預測")

if submitted:
    input_data = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_year": arrival_date_year,
        "arrival_date_month": arrival_date_month,
        "arrival_date_week_number": arrival_date_week_number,
        "arrival_date_day_of_month": arrival_date_day_of_month,
        "stays_in_weekend_nights": stays_in_weekend_nights,
        "stays_in_week_nights": stays_in_week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "country": country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": is_repeated_guest,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_bookings_not_canceled,
        "reserved_room_type": reserved_room_type,
        "assigned_room_type": assigned_room_type,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "agent": agent,
        "company": company,
        "days_in_waiting_list": days_in_waiting_list,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests,
        "total_guests": adults + children + babies,
        "total_nights": stays_in_weekend_nights + stays_in_week_nights,
        "room_changed": int(reserved_room_type != assigned_room_type)
    }])

    input_data = input_data[required_cols]

    pred = int(model.predict(input_data)[0])
    prob_cancel = float(model.predict_proba(input_data)[0][1])

    if pred == 1:
        st.error(f"預測結果：取消；取消機率：{prob_cancel:.2%}")
    else:
        st.success(f"預測結果：已入住 / 未取消；取消機率：{prob_cancel:.2%}")

    st.write("本次輸入資料")
    st.dataframe(input_data, use_container_width=True)

st.subheader("資料預覽")
st.dataframe(df.head(200), use_container_width=True)
