import streamlit as st, pandas as pd, numpy as np, joblib

model = joblib.load("model.joblib")
st.title("Term deposit: will this client subscribe?")

age      = st.number_input("Age", 17, 98, 40)
job      = st.selectbox("Job", ["admin.","blue-collar","entrepreneur","housemaid","management",
                                "retired","self-employed","services","student","technician",
                                "unemployed","unknown"])
marital  = st.selectbox("Marital", ["married","single","divorced","unknown"])
education= st.selectbox("Education", ["basic.4y","basic.6y","basic.9y","high.school",
                                      "professional.course","university.degree","unknown"])
default  = st.selectbox("Credit in default?", ["no","unknown","yes"])
contact  = st.selectbox("Contact", ["cellular","telephone"])
month    = st.selectbox("Month", ["mar","apr","may","jun","jul","aug","sep","oct","nov","dec"])
day      = st.selectbox("Day", ["mon","tue","wed","thu","fri"])
campaign = st.number_input("Calls this campaign", 1, 60, 1)
previous = st.number_input("Contacts before this campaign", 0, 10, 0)
pdays    = st.number_input("Days since last contact (999 = never)", 0, 999, 999)
poutcome = st.selectbox("Previous outcome", ["nonexistent","failure","success"])
euribor  = st.number_input("euribor3m", 0.5, 5.1, 4.86)
cpi      = st.number_input("cons.price.idx", 92.0, 95.0, 93.99)
cci      = st.number_input("cons.conf.idx", -51.0, -26.0, -36.4)

# same feature engineering as the notebook
row = pd.DataFrame([{
    "age": age, "job": job, "marital": marital,
    "education": education,
    "contact": contact, "month": month, "day_of_week": day,
    "previous": previous, "poutcome": poutcome,
    "cons.price.idx": cpi, "cons.conf.idx": cci, "euribor3m": euribor,
    "default_unknown": int(default == "unknown"),
    "pdays_known": int(pdays != 999),
    "contacted_before": int(previous > 0),
    "log_campaign": np.log1p(campaign),
    "age_bin": "<30" if age < 30 else ("30-60" if age <= 60 else "60+"),
}])

if st.button("Predict"):
    p = model.predict_proba(row)[0, 1]
    st.metric("Probability of yes", f"{p:.1%}")
    st.write("✅ Call (above 0.15)" if p >= 0.15 else "❌ Don't call (below 0.15)")
