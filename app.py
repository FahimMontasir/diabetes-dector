import gradio as gr
import pandas as pd
import pickle

# 1. Load the Model
with open("diabetes_model.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, 
                    insulin, bmi, diabetes_pedigree, age):
    
    # Calculate engineered features
    bmi_age_interaction = bmi * age
    glucose_insulin_ratio = glucose / (insulin + 1)
    
    if age <= 30:
        age_group = 0
    elif age <= 50:
        age_group = 1
    else:
        age_group = 2
    
    # Pack inputs into a DataFrame
    input_df = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, diabetes_pedigree, age,
        bmi_age_interaction, glucose_insulin_ratio, age_group
    ]],
        columns=[
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
            'BMI_Age_Interaction', 'Glucose_Insulin_Ratio', 'Age_Group'
        ]
    )
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    
    # Return formatted result
    result = "DIABETES DETECTED" if prediction == 1 else "NO DIABETES"
    confidence = probability[1] if prediction == 1 else probability[0]
    
    return f"{result}\nConfidence: {confidence*100:.2f}%\nNo Diabetes: {probability[0]*100:.2f}% | Diabetes: {probability[1]*100:.2f}%"

# 3. The App Interface
inputs = [
    gr.Number(label="Pregnancies", value=1),
    gr.Slider(0, 200, step=1, label="Glucose Level (mg/dL)", value=120),
    gr.Slider(0, 140, step=1, label="Blood Pressure (mm Hg)", value=70),
    gr.Slider(0, 100, step=1, label="Skin Thickness (mm)", value=20),
    gr.Slider(0, 900, step=1, label="Insulin Level (μU/mL)", value=80),
    gr.Slider(0, 70, step=0.1, label="BMI (Body Mass Index)", value=25),
    gr.Number(label="Diabetes Pedigree Function", value=0.5),
    gr.Slider(21, 100, step=1, label="Age (years)", value=30)
]

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs="text",
    title="Diabetes Detection System",
    examples=[
        [6, 148, 72, 35, 0, 33.6, 0.627, 50],
        [1, 85, 66, 29, 0, 26.6, 0.351, 31],
        [8, 183, 64, 0, 0, 23.3, 0.672, 32],
        [0, 137, 40, 35, 168, 43.1, 2.288, 33]
    ]
)

app.launch(share=True)
