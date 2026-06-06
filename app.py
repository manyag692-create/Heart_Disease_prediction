import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Heart AI Predictor",
    page_icon="❤️",
    layout="wide"
)

# ---------------- CSS ----------------
st.markdown("""
<style>

body{
    background:white;
}

.main{
    background:white;
}

.hero{
    padding:25px;
    border-radius:25px;
    background:linear-gradient(135deg,#ffffff,#f1f7ff);
    box-shadow:0 10px 30px rgba(0,0,0,0.08);
    text-align:center;
}

.card{
    background:white;
    padding:20px;
    border-radius:20px;
    box-shadow:0 8px 25px rgba(0,0,0,0.1);
    margin:10px;
}

.title{
    font-size:45px;
    font-weight:800;
    color:#0b3d91;
}

.subtitle{
    color:#555;
    font-size:18px;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:15px;
    background:#0b3d91;
    color:white;
    font-size:18px;
}

</style>
""",unsafe_allow_html=True)



# ---------------- LOAD DATA ----------------
model = joblib.load("optimised_decision_tree_model.pkl")
df = pd.read_csv("heart.csv")


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">

<div class="title">
❤️ Heart AI Predictor
</div>

<div class="subtitle">
Smart Machine Learning System for Heart Risk Prediction
</div>

</div>
""",unsafe_allow_html=True)



# ---------------- METRICS ----------------
c1,c2,c3 = st.columns(3)

with c1:
    st.metric("Dataset Records",len(df))

with c2:
    st.metric("Features",df.shape[1])

with c3:
    st.metric("AI Model","Decision Tree")


st.write("")


# ---------------- TABS ----------------

tab1,tab2,tab3 = st.tabs(
    ["🔮 Prediction","📊 Analytics","🧠 About Model"]
)


# ---------------- PREDICTION ----------------
with tab1:

    st.markdown(
    "<div class='card'>",
    unsafe_allow_html=True
    )

    st.subheader("Enter Patient Details")


    cols = st.columns(3)

    inputs=[]

    for i,col in enumerate(df.drop("target",axis=1).columns):

        with cols[i%3]:

            value = st.number_input(
                col,
                value=float(df[col].mean())
            )

            inputs.append(value)


    if st.button("🚀 Predict Heart Condition"):


        result=model.predict([inputs])[0]


        if result==1:

            st.error(
            "⚠️ Higher possibility of heart disease detected"
            )

        else:

            st.success(
            "✅ Low risk detected"
            )


    st.markdown("</div>",unsafe_allow_html=True)




# ---------------- ANALYTICS ----------------

with tab2:

    st.markdown(
    "<div class='card'>",
    unsafe_allow_html=True
    )

    st.subheader("Dataset Insights")


    fig=px.histogram(
        df,
        x=df.columns[0],
        title="Feature Distribution"
    )

    st.plotly_chart(fig,use_container_width=True)



    fig2=px.scatter_matrix(
        df,
        dimensions=df.columns[:5],
        title="Feature Relationship"
    )

    st.plotly_chart(fig2,use_container_width=True)


    st.markdown("</div>",unsafe_allow_html=True)




# ---------------- ABOUT ----------------

with tab3:

    st.markdown("""
    <div class="card">

    ### 🤖 Machine Learning Details

    - Algorithm : Decision Tree Classifier  
    - Dataset : Heart Disease Dataset  
    - UI : Streamlit  
    - Visualization : Plotly  

    This AI system predicts possible heart risk based on user inputs.

    </div>
    """,
    unsafe_allow_html=True
    )