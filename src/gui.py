import tkinter as tk
from tkinter import font

from engine import MODEL_PATH, ChatEngine

if not MODEL_PATH.exists():  # first run: train the chatbot (a few seconds)
    from train import train
    train()
engine = ChatEngine()

bot_name = "AgriBot-CAR"

def get_response(msg):
    # Same engine as the web app (no soil photo here, so scan questions ask for a scan first).
    return engine.reply(msg)["reply"].replace("**", "")

class ChatApplication:
    def __init__(self):
        self.window = tk.Tk()
        self._setup_main_window()
        
    def run(self):
        self.window.mainloop()
        
    def _setup_main_window(self):
        self.window.title("AgriBot-CAR")
        self.window.resizable(width=False, height=False)
        self.window.configure(width=470, height=550, bg="#1E1E1E")
        
        # Chat History Text Widget
        self.text_widget = tk.Text(self.window, width=20, height=2, bg="#1E1E1E", fg="#FFFFFF",
                                font="Helvetica 12", padx=5, pady=5)
        self.text_widget.place(relheight=0.745, relwidth=1, rely=0.08)
        self.text_widget.configure(cursor="arrow", state=tk.DISABLED)
        
        # Scrollbar
        scrollbar = tk.Scrollbar(self.text_widget)
        scrollbar.place(relheight=1, relx=0.974)
        scrollbar.configure(command=self.text_widget.yview)
        
        # Bottom Label (Input Area Background)
        bottom_label = tk.Label(self.window, bg="#2C2C2C", height=80)
        bottom_label.place(relwidth=1, rely=0.825)
        
        # Input Field
        self.msg_entry = tk.Entry(bottom_label, bg="#3C3C3C", fg="#FFFFFF", font="Helvetica 12")
        self.msg_entry.place(relwidth=0.74, relheight=0.06, rely=0.008, relx=0.011)
        self.msg_entry.focus()
        self.msg_entry.bind("<Return>", self._on_enter_pressed)
        
        # Send Button
        send_button = tk.Button(bottom_label, text="Send", font="Helvetica 12 bold", 
                                width=20, bg="#4CAF50", fg="#FFFFFF", command=lambda: self._on_enter_pressed(None))
        send_button.place(relx=0.77, rely=0.008, relheight=0.06, relwidth=0.22)
        
        # Initial Greeting
        self._insert_message("Naimbag a bigat! Ania ti maitulongko maipapan iti dagam? (Hello! How can I help with your soil?)", bot_name)

    def _on_enter_pressed(self, event):
        msg = self.msg_entry.get()
        self._insert_message(msg, "You")
        
    def _insert_message(self, msg, sender):
        if not msg:
            return
        
        self.msg_entry.delete(0, tk.END)
        msg1 = f"{sender}: {msg}\n\n"
        self.text_widget.configure(state=tk.NORMAL)
        self.text_widget.insert(tk.END, msg1)
        self.text_widget.configure(state=tk.DISABLED)
        
        if sender == "You":
            response = get_response(msg)
            self._insert_message(response, bot_name)
            
        self.text_widget.see(tk.END)

if __name__ == "__main__":
    app = ChatApplication()
    app.run()