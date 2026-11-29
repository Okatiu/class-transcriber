' Starts the transcriber with its tray icon (no console window) and keeps it running:
' if it crashes, it is started again after 60 seconds. Quit from the tray menu ends it for good
' (exit code 0), until the next login or until this file is run again.
' If another watcher is already running, the new one exits at once (single-instance lock, code 0).
' stop.bat stops both this launcher and the watcher.
' The Startup folder holds a copy of this file (class-transcriber.vbs): keep the two the same.
'
' It runs the base pythonw.exe with __PYVENV_LAUNCHER__ pointing at the venv (what the venv's own
' pythonw.exe does), because the venv's pythonw.exe of Python 3.13.0 starts a console python.exe,
' which Windows 11 shows as a Windows Terminal window; closing that window killed the watcher.
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "C:\Users\palag\class-transcriber"
sh.Environment("PROCESS")("__PYVENV_LAUNCHER__") = "C:\Users\palag\class-transcriber\.venv\Scripts\pythonw.exe"
Do
    code = sh.Run("""C:\Users\palag\AppData\Local\Programs\Python\Python313\pythonw.exe"" ""C:\Users\palag\class-transcriber\tray.py""", 0, True)
    If code = 0 Then Exit Do
    WScript.Sleep 60000
Loop
