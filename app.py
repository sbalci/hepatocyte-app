import streamlit as st


st.set_page_config(page_title='Сегментация паренхимы печени', layout='wide')

app = st.navigation([
    st.Page('pages/patients.py', title='Пациенты'),
    st.Page('pages/patient_page.py', title='Анализы'),
], )

app.run()
