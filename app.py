import json

import joblib
import pandas as pd
import streamlit as st

from credit_risk import FEATURES, META_PATH, MODEL_PATH

st.set_page_config(page_title="Кредитен риск")


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text(encoding="utf8"))


model, meta = load_artifacts()
threshold = meta["threshold"]

st.title("Класификатор за одобрение на кредити")
st.write("Въведете информация за кандидата, за да предвидите кредитния риск.")

age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex = st.selectbox("Sex", ["male", "female"])
job = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)
housing = st.selectbox("Housing", ["own", "free", "rent"])
saving_accounts = st.selectbox("Saving Accounts", ["little", "moderate", "quite rich", "rich", "Unknown"])
checking_account = st.selectbox("Checking Account", ["little", "moderate", "rich", "Unknown"])
credit_amount = st.number_input("Credit Amount", min_value=0, value=1000)
duration = st.number_input("Duration (months)", min_value=1, value=12)
purpose = st.selectbox("Purpose", ["car", "furniture/equipment", "radio/TV", "domestic appliances",
                                   "repairs", "education", "business", "vacation/others"])

if st.button("Извод"):
    row = pd.DataFrame([{
        "Age": age, "Sex": sex, "Job": job, "Housing": housing,
        "Saving accounts": saving_accounts, "Checking account": checking_account,
        "Credit amount": credit_amount, "Duration": duration, "Purpose": purpose,
    }])[FEATURES]
    score = float(model.predict_proba(row)[0, 1])

    if score >= threshold:
        st.error("🛑 Лош (повишен риск)")
    else:
        st.success("✅ Добър")
    st.metric("Рисков скор", f"{score:.0%}")
    st.progress(min(score, 1.0))
    st.caption(f"Прагът за маркиране като „лош“ е {threshold:.2f} и е настроен да хваща повечето "
               "лоши кредити (F2), което води до много фалшиви тревоги. Скорът е ранг на риска, а не "
               "калибрирана вероятност.")

st.info("Демонстрационен модел, обучен върху 1000 записа от немския кредитен набор. "
        "Не е подходящ за реални кредитни решения.")
