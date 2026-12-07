@REM Write the full list of installed packages to ..\requirements-lock.txt.
call ..\env\scripts\activate.bat
pip freeze > ..\requirements-lock.txt
ECHO Updated requirements-lock.txt
PAUSE
