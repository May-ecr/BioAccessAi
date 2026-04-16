import tkinter as tk
import subprocess
import sys
import threading

def ejecutar(script):
    threading.Thread(
        target=lambda: subprocess.run([sys.executable, script])
    ).start()

ventana = tk.Tk()
ventana.title("Sistema de Reconocimiento Facial")
ventana.geometry("500x400")
ventana.config(bg="#121212")

titulo = tk.Label(
    ventana,
    text="Sistema de Acceso Facial",
    font=("Segoe UI", 18, "bold"),
    fg="white",
    bg="#121212"
)
titulo.pack(pady=30)

subtitulo = tk.Label(
    ventana,
    text="Selecciona una opción",
    font=("Segoe UI", 11),
    fg="#bbbbbb",
    bg="#121212"
)
subtitulo.pack(pady=5)

btn_registro = tk.Button(
    ventana,
    text="Registrar Usuario",
    command=lambda: ejecutar("registro.py"),
    font=("Segoe UI", 12, "bold"),
    bg="#1f6feb",
    fg="white",
    activebackground="#388bfd",
    width=25,
    height=2,
    bd=0,
    cursor="hand2"
)
btn_registro.pack(pady=20)

btn_reconocimiento = tk.Button(
    ventana,
    text="Reconocimiento Facial",
    command=lambda: ejecutar("reconocimiento.py"),
    font=("Segoe UI", 12, "bold"),
    bg="#2ea043",
    fg="white",
    activebackground="#3fb950",
    width=25,
    height=2,
    bd=0,
    cursor="hand2"
)
btn_reconocimiento.pack(pady=10)

footer = tk.Label(
    ventana,
    text="Proyecto de IA • Reconocimiento Facial",
    font=("Segoe UI", 9),
    fg="#777777",
    bg="#121212"
)
footer.pack(side="bottom", pady=20)

ventana.mainloop()