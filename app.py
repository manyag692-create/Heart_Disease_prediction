import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import time


# ================= CONFIG =================

st.set_page_config(
    page_title="Heart AI",
    page_icon="❤️",
    layout="wide"
)


# ================= LOAD =================

model = joblib.load("optimised_decision_tree_model.pkl")
df = pd.read_csv("heart.csv")


# ================= CSS =================

st.markdown("""
<style>

body{
background:white;
}

.main{
background:white;
}


@keyframes pulse{
0%{
transform:scale(1);
}

50%{
transform:scale(1.15);
}

100%{
transform:scale(1);
}

}


.heart{
font-size:80px;
animation:pulse 1.5s infinite;
text-align:center;
}


.hero{

background:linear-gradient(
135deg,
#ffffff,
#eaf3ff
);

padding:30px;
border-radius:25px;

box-shadow:
0 15px 35px rgba(0,0,0,0.1);

text-align:center;

animation:fade 1s;

}


@keyframes fade{

from{
opacity:0;
transform:translateY(20px);
}

to{
opacity:1;
transform:translateY(0);
}

}



.card{

background:white;

padding:25px;

border-radius:20px;

box-shadow:
0 10px 25px rgba(0,0,0,.1);

}



.title{

font-size:45px;
font-weight:900;
color:#0b3d91;

}



.stButton>button{

width:100%;

border-radius:20px;

height:55px;

background:#0b3d91;

color:white;

font-size:20px;

}



</style>

""",
unsafe_allow_html=True)




# ================= HEADER =================


st.markdown(
"""
<div class="hero">

<div class="heart">
❤️
</div>

<div class="title">
Heart AI Predictor
</div>

<p>
AI powered heart disease prediction system
</p>

</div>
""",
unsafe_allow_html=True
)



st.write("")


# ================= SIDEBAR =================


page = st.sidebar.radio(
"Navigation",
[
"🏠 Home",
"🔮 Prediction",
"📊 Analytics",
"🤖 Model"
]
)



# ================= HOME =================


if page=="🏠 Home":


    a,b,c=st.columns(3)


    a.metric(
    "Patients",
    len(df)
    )

    b.metric(
    "Features",
    df.shape[1]
    )


    c.metric(
    "Algorithm",
    "Decision Tree"
    )


    st.markdown(
    """
    <div class="card">

    ### 🚀 Welcome

    This application uses Machine Learning
    to analyze heart health parameters
    and predict possible heart disease risk.

    </div>

    """,
    unsafe_allow_html=True
    )



# ================= PREDICTION =================


elif page=="🔮 Prediction":


    st.markdown(
    "<div class='card'>",
    unsafe_allow_html=True
    )


    st.subheader(
    "Enter Patient Details"
    )


    features=df.drop(
    "target",
    axis=1
    ).columns



    values=[]


    col1,col2,col3=st.columns(3)


    for i,f in enumerate(features):

        with [col1,col2,col3][i%3]:

            if f=="sex":

                val=st.selectbox(
                "Sex",
                [0,1],
                format_func=lambda x:
                "Female" if x==0 else "Male"
                )

            elif f=="thal":

                val=st.selectbox(
                "Thal",
                [1,2,3]
                )

            else:

                val=st.number_input(
                f,
                value=float(df[f].mean())
                )


            values.append(val)



    if st.button(
    "🚀 Predict"
    ):


        with st.spinner(
        "AI analysing heart pattern..."
        ):

            time.sleep(1)



        pred=model.predict(
        [values]
        )[0]


        prob=model.predict_proba(
        [values]
        )[0][1]*100



        fig=go.Figure(
        go.Indicator(
        mode="gauge+number",
        value=prob,
        title={
        "text":"Risk Probability"
        },
        gauge={
        "axis":{
        "range":[0,100]
        }
        }
        )
        )


        st.plotly_chart(
        fig,
        use_container_width=True
        )


        if pred==1:

            st.error(
            f"⚠️ High Risk Detected ({prob:.2f}%)"
            )


        else:

            st.success(
            f"✅ Low Risk Detected ({prob:.2f}%)"
            )



    st.markdown(
    "</div>",
    unsafe_allow_html=True
    )




# ================= ANALYTICS =================


elif page=="📊 Analytics":


    st.markdown(
    "<div class='card'>",
    unsafe_allow_html=True
    )


    st.subheader(
    "Dataset Analytics"
    )


    fig=px.histogram(
    df,
    x="age",
    title="Age Distribution"
    )


    st.plotly_chart(
    fig,
    use_container_width=True
    )



    fig2=px.scatter(
    df,
    x="age",
    y="chol",
    color="target",
    title="Age vs Cholesterol"
    )


    st.plotly_chart(
    fig2,
    use_container_width=True
    )


    st.markdown(
    "</div>",
    unsafe_allow_html=True
    )





# ================= MODEL =================


else:


    st.markdown(
    """
    <div class="card">

    ## 🤖 Model Information

    ✔ Decision Tree Classifier

    ✔ Trained on Heart Disease Dataset

    ✔ Streamlit Interactive Dashboard

    ✔ Real Time Prediction

    ✔ Data Visualization

    </div>

    """,
    unsafe_allow_html=True
    )