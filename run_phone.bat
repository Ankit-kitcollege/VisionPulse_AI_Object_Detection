@echo off
cd /d "C:\Users\Ankit Yadav\OneDrive\Desktop\VisionPulse_AI_Object_Detection"
call venv\Scripts\activate.bat
python -m streamlit run app/app.py --server.address 0.0.0.0
