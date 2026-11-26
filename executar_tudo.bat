@echo off
echo ==========================================
echo Detector de Doencas em Folhas
echo ==========================================

call .venv\Scripts\activate

echo.
echo [1/4] Baixando dataset...
python download_dataset.py
if errorlevel 1 goto erro

echo.
echo [2/4] Preparando os dados...
python prepare_data.py
if errorlevel 1 goto erro

echo.
echo [3/4] Treinando o modelo...
python train.py
if errorlevel 1 goto erro

echo.
echo [4/4] Avaliando o modelo...
python evaluate.py
if errorlevel 1 goto erro

echo.
echo ==========================================
echo Projeto concluido!
echo Para abrir a interface:
echo streamlit run app.py
echo ==========================================
goto fim

:erro
echo.
echo Ocorreu um erro. Veja a mensagem acima.
pause
exit /b 1

:fim
pause
