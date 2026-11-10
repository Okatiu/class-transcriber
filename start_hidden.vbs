' Starts the transcriber in the background (no console window) and keeps it running:
' if the watcher exits for any reason, it is started again after 60 seconds.
' If another watcher is already running, the new one exits at once (single-instance lock).
' stop.bat stops both this launcher and the watcher.
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "C:\Users\palag\class-transcriber"
Do
    sh.Run """C:\Users\palag\class-transcriber\.venv\Scripts\pythonw.exe"" ""C:\Users\palag\class-transcriber\transcriber.py""", 0, True
    WScript.Sleep 60000
Loop
