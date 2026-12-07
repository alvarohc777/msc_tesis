@REM Create the virtual environment ..\env with Python 3.9 and install the dependencies.
@REM Python 3.9 is the version used for the article (torch 1.13.1).
py -3.9 -m venv ..\env
call ..\env\scripts\activate.bat
python -m pip install -r ..\requirements.txt
ECHO Virtual environment installed
PAUSE
