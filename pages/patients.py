import time

import streamlit as st
import os


@st.dialog('Добавление пациента')
def add_new_patient():
    with st.form('Заполните данные'):
        fullname = st.text_input(label='ФИО')
        submit = st.form_submit_button('Зарегистрировать')
        if fullname and submit:
            os.mkdir(os.path.join('data', fullname))
            st.success('Пациент успешно зарегистрирован')
            time.sleep(3)
            st.rerun()
        elif not fullname and submit:
            st.error('Заполните все поля')


registered_patients = os.listdir('data')  # TODO обращение в БД
if not registered_patients:
    st.info('В базе данных пока нет пациентов')

patient = st.selectbox('Выберите пациента', options=registered_patients, index=None, placeholder='')
if patient:
    st.session_state['current_patient'] = patient
    st.switch_page('pages/patient_page.py')

add_patient_btn = st.button(label='Добавить пациента', icon=':material/add:')
if add_patient_btn:
    add_new_patient()


