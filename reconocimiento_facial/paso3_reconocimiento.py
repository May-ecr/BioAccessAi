"""
paso3_reconocimiento.py
Reconocimiento facial en tiempo real con LBPH.
Lee employees.json, entrena con las fotos registradas y
muestra ACCESO PERMITIDO o ACCESO DENEGADO en pantalla.
Presiona ESC para salir.
"""

import cv2
import json
import numpy as np
from pathlib import Path
from PIL import Image


# ── Configuración ────────────────────────────────────────────────────────────
JSON_PATH       = Path("employees.json")
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
UMBRAL          = 70
COOLDOWN_MAX    = 90

# Colores BGR
COLOR_PERMITIDO = (0, 200, 80)
COLOR_DENEGADO  = (0, 50, 220)
COLOR_BORDE     = (200, 200, 200)


# ── Carga de datos ───────────────────────────────────────────────────────────

def cargar_usuarios() -> list:
    if not JSON_PATH.exists():
        print("[ERROR] No se encontró employees.json.")
        print("  Ejecuta primero paso2_registro.py para registrar usuarios.")
        exit()
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("employees", [])


# ── Entrenamiento LBPH ───────────────────────────────────────────────────────

def entrenar_reconocedor(usuarios: list):
    detector  = cv2.CascadeClassifier(CASCADE_PATH)
    faces     = []
    labels    = []
    id_map    = {}

    print("\n[INFO] Entrenando reconocedor con usuarios registrados...")

    for idx, usuario in enumerate(usuarios):
        ruta = Path(usuario["imagen"])
        if not ruta.exists():
            print(f"  [AVISO] Imagen no encontrada: {ruta} — omitiendo {usuario['nombre']}")
            continue

        img_gris = np.array(Image.open(ruta).convert("L"), dtype=np.uint8)
        rostros  = detector.detectMultiScale(img_gris, 1.1, 5, minSize=(40, 40))

        if len(rostros) == 0:
            print(f"  [AVISO] Sin rostro detectable en: {ruta} — omitiendo {usuario['nombre']}")
            continue

        x, y, w, h = rostros[0]
        faces.append(img_gris[y:y+h, x:x+w])
        labels.append(idx)
        id_map[idx] = usuario["id"]

        print(f"  [OK] {usuario['nombre']} ({usuario['id']})")

    if not faces:
        print("[ERROR] No se pudo entrenar con ninguna imagen.")
        exit()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))

    print(f"[INFO] Listo — {len(faces)} usuario(s) en el sistema.\n")
    return recognizer, id_map


# ── Overlay de resultado ─────────────────────────────────────────────────────

def dibujar_resultado(frame, x, y, w, h, usuario, color):
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    if usuario:
        panel_y = y + h + 5
        panel_h = 95
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, panel_y), (x+w+60, panel_y+panel_h), color, -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(frame, "ACCESO PERMITIDO",
                    (x+5, panel_y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.putText(frame, f"Nombre : {usuario['nombre']}",
                    (x+5, panel_y+38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        cv2.putText(frame, f"ID     : {usuario['id']}",
                    (x+5, panel_y+55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        cv2.putText(frame, f"Edad   : {usuario['edad']} anos",
                    (x+5, panel_y+72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        cv2.putText(frame, f"Carrera: {usuario['carrera']}",
                    (x+5, panel_y+89), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    else:
        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame, "ACCESO DENEGADO",
                    (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)


# ── Clase principal ───────────────────────────────────────────────────────────

class SistemaAcceso:

    def __init__(self):
        self.cap       = cv2.VideoCapture(0)
        _, self.frame  = self.cap.read()
        cv2.namedWindow("Sistema de Acceso Facial")

        self.detector  = cv2.CascadeClassifier(CASCADE_PATH)
        self.usuarios  = cargar_usuarios()
        self.recognizer, self.id_map = entrenar_reconocedor(self.usuarios)

        self.ultimo_resultado  = None
        self.ultimo_box        = None
        self.cooldown          = 0

    def buscar_usuario(self, label: int) -> dict | None:
        if label in self.id_map:
            uid = self.id_map[label]
            for usuario in self.usuarios:
                if usuario["id"] == uid:
                    return usuario
        return None

    def start(self):
        print("[INFO] Sistema activo. Presiona ESC para salir.\n")

        while True:
            ret, self.frame = self.cap.read()
            if not ret:
                break

            vis  = self.frame.copy()
            gris = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

            rostros = self.detector.detectMultiScale(
                gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            # ── Identificación ──
            if len(rostros) > 0 and self.cooldown == 0:
                x, y, w, h = rostros[0]
                face_roi = gris[y:y+h, x:x+w]
                label, conf = self.recognizer.predict(face_roi)

                if conf <= UMBRAL:
                    usuario = self.buscar_usuario(label)
                    self.ultimo_resultado = usuario
                    print(f"[✓] PERMITIDO — {usuario['nombre']} ({usuario['id']})  confianza: {conf:.1f}")
                else:
                    self.ultimo_resultado = "denegado"
                    print(f"[✗] DENEGADO — rostro no reconocido  confianza: {conf:.1f}")

                self.ultimo_box = (x, y, w, h)
                self.cooldown   = COOLDOWN_MAX

            if self.cooldown > 0:
                self.cooldown -= 1

            # ── Dibujar resultado ──
            if self.ultimo_box:
                x, y, w, h = self.ultimo_box
                if self.ultimo_resultado and self.ultimo_resultado != "denegado":
                    dibujar_resultado(vis, x, y, w, h, self.ultimo_resultado, COLOR_PERMITIDO)
                elif self.ultimo_resultado == "denegado":
                    dibujar_resultado(vis, x, y, w, h, None, COLOR_DENEGADO)

            # ── Dibujar rostros detectados ──
            for (rx, ry, rw, rh) in rostros:
                if self.ultimo_box != (rx, ry, rw, rh):
                    cv2.rectangle(vis, (rx, ry), (rx+rw, ry+rh), COLOR_BORDE, 1)

            # ── HUD ──
            cv2.putText(vis, f"Usuarios: {len(self.usuarios)}  |  ESC para salir",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

            cv2.imshow("Sistema de Acceso Facial", vis)

            if cv2.waitKey(5) == 27:
                print("\n[INFO] Sistema detenido.")
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    SistemaAcceso().start()