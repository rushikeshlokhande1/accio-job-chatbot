import streamlit as st
from langchain_code import create_vecter_dv,get_qa_chain
st.title("ACCIO JOB ChatBot")
btn=st.button("Create Knowledgebase")
if btn:
    pass
question=st.text_input("Questions : ")
if question:
    chain=get_qa_chain()
    response=chain(question)
    st.header("Answer")
    st.write(response['result'])