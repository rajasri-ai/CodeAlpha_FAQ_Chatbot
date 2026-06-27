import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("FAQ Chatbot")

faq_data = {
    "What is Artificial Intelligence?": "Artificial Intelligence (AI) is the simulation of human intelligence in machines.",
    "What is Machine Learning?": "Machine Learning is a branch of AI that enables computers to learn from data.",
    "What is Python?": "Python is a popular programming language used for AI, web development, and data science.",
    "What is Streamlit?": "Streamlit is a Python framework used to build interactive web applications.",
    "What is Deep Learning?": "Deep Learning is a subset of Machine Learning that uses neural networks.",
    "What is NLP?": "Natural Language Processing (NLP) helps computers understand human language.",
    "What is Data Science?": "Data Science is the process of analyzing data to gain useful insights.",
    "What is a Chatbot?": "A chatbot is a software application that can interact with users using text or voice.",
    "What is GitHub?": "GitHub is a platform used to store and manage code repositories.",
    "What is CodeAlpha?": "CodeAlpha provides internship opportunities and real-world software development projects."
}

questions = list(faq_data.keys())

user_question = st.text_input("Ask your question")

if st.button("Get Answer"):
    if user_question.strip() == "":
        st.warning("Please enter a question.")
    else:
        vectorizer = TfidfVectorizer()

        vectors = vectorizer.fit_transform(questions + [user_question])

        similarity = cosine_similarity(vectors[-1], vectors[:-1])

        best_match = similarity.argmax()

        st.success("Answer")

        st.write(faq_data[questions[best_match]])