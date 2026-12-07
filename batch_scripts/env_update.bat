@REM Install or update the dependencies in ..\env.
call ..\env\scripts\activate.bat
python -m pip install -r ..\requirements.txt
ECHO Packages updated
PAUSE
