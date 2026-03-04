import pyttsx3
import threading

def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.setProperty('volume', 1.0)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    thread = threading.Thread(target=run)
    thread.start()