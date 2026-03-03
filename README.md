# Diabetes Detection ML Project 🏥

Machine Learning model for diabetes prediction using Random Forest Classifier with Gradio web interface.

## 🚀 Live Demo

**Try it here:** [https://huggingface.co/spaces/fahimmontasir001/diabetes-detector](https://huggingface.co/spaces/fahimmontasir001/diabetes-detector)

![Diabetes Detection Interface](screenshots/interface.png)

## 📊 Dataset

Pima Indians Diabetes Database with 8 medical features:

- Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age

## 🛠️ Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Launch web interface
python app.py
```

## 🎯 Model Performance

- **Accuracy**: ~77-80%
- **Algorithm**: Random Forest Classifier
- **Features**: 8 input + 3 engineered features

## ⚠️ Disclaimer

This model is for educational purposes only. Consult healthcare professionals for medical advice.

---

**Live App**: [https://huggingface.co/spaces/fahimmontasir001/diabetes-detector](https://huggingface.co/spaces/fahimmontasir001/diabetes-detector)
