@echo off
echo 🚀 Hayvan Tanıyıcı AI Website Başlatılıyor...
echo.

cd /d %~dp0

echo 📦 Gerekli paketler kontrol ediliyor...
pip install -r requirements.txt

echo.
echo 🌐 Website başlatılıyor...
echo 📱 Tarayıcınızda http://localhost:5000 adresini açın
echo.
echo ⏹️  Durdurmak için Ctrl+C basın
echo.

python app.py

pause