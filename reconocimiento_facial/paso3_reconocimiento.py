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
import face_recognition #libreria que sustituye a LBPH
import pickle #es para que guarde el entrenamiento y no lo haga vada vez que se ejecuta 


# ── Configuración ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "employees.json"
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
UMBRAL          = 40 #umbral de aceptacion 
COOLDOWN_MAX    = 90 #evita que detecte muchas veces seguidas 
ENCODINGS_PATH = BASE_DIR / "encodings.pkl"#damos la dirección en la q se guardaran los datos del entrenamiento 

# Colores BGR
COLOR_PERMITIDO = (0, 200, 80)
COLOR_DENEGADO  = (0, 50, 220)
COLOR_BORDE     = (200, 200, 200)


######   guardar entrenamiento 

def guardarEncodings(encodings, nombres):
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump({"encodings": encodings, "nombres": nombres}, f)


############ cargamos la infromacion guardada 
def cargarEncodings():
    if not ENCODINGS_PATH.exists():
        return None, None
    
    with open(ENCODINGS_PATH, "rb") as f:
        data = pickle.load(f)
    
    return data["encodings"], data["nombres"]

# ── Carga de datos ───────────────────────────────────────────────────────────

def cargarBaseDeDatos(usuarios):
    encodings = []
    nombres = []
    print("[INFO] cargando base de datos...")
    
    for usuario in usuarios:
        carpeta = Path(usuario["carpeta"])

        for ruta in carpeta.glob("*"):
            if ruta.suffix.lower() not in [".jpg", ".png", ".jpeg"]:
                continue
            imagen = face_recognition.load_image_file(str(ruta)) #esta linea 
            caras = face_recognition.face_encodings(imagen) #y esa, convierten la cara en un vector matematico 

            if len(caras) == 0:
                print(f"[AVISO] no se detectó rostro en {ruta}")
                continue

            encodings.append(caras[0])
            nombres.append(usuario["nombre"])

        print(f"[OK] {usuario['nombre']} cargando")

    return encodings, nombres

        
def cargar_usuarios() -> list:
    if not JSON_PATH.exists():
        print("[ERROR] No se encontró employees.json.")
        print("  Ejecuta primero paso2_registro.py para registrar usuarios.")
        exit()
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("employees", [])


# ── Entrenamiento LBPH ───────────────────────────────────────────────────────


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

    def __init__(self): #constructor de la clase 

        ###aqui es donde se hace el entrenamiento, esta es la parte que tarda (como unos 40-60 segundos )
        self.cap       = cv2.VideoCapture(0)
        _, self.frame  = self.cap.read()
        cv2.namedWindow("Sistema de Acceso Facial")

        self.detector  = cv2.CascadeClassifier(CASCADE_PATH)
        self.usuarios  = cargar_usuarios()
        #self.recognizer, self.id_map = entrenar_reconocedor(self.usuarios) reemplazamos este entrenamiento por el nuevo
        #self.encodings, self.nombres = cargarBaseDeDatos(self.usuarios)

        #este bloque es para general el pkl 

        self.encodings, self.nombres = cargarEncodings()
        if self.encodings is None:
            print("[INFO] Generando encodings por primera vez...")
            self.encodings, self.nombres = cargarBaseDeDatos(self.usuarios)
            guardarEncodings(self.encodings, self.nombres)
        else:
            print("[INFO] Encodings cargados desde el archivo :)")
        self.ultimo_resultado  = None
        self.ultimo_box        = None
        self.cooldown          = 0
    
    def buscar_usuario_por_nombre(self, nombre):
        for usuario in self.usuarios:
            if usuario["nombre"] == nombre:
                return usuario
        return None
    

    def start(self):
        print("[INFO] Sistema activo. Presiona ESC para salir.\n")

        while True:#otro loop infinito 
            ret, self.frame = self.cap.read()
            if not ret:
                break

            vis  = self.frame.copy()
            gris = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)

            rostros = self.detector.detectMultiScale( #detectamos el rostro 
                gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

        
            if len(rostros) > 0 and self.cooldown == 0: #si hay un rostro procedemos con la identificacion 
                x, y, w, h = rostros[0]
                margen = int(0.2 * w)###igual normalizamos la fotos para tener un buen dataset

                x1 = max(x - margen, 0)
                y1 = max(x - margen, 0)
                x2 = x + w + margen
                y2 = y + h + margen


                face_roi = gris[y1:y2, x1:x2] #recorytamos la foto y nos quedamos unicacmente con el rostro 

                if face_roi is None or face_roi.size == 0:
                    continue

                face_roi = cv2.resize(face_roi, (150, 150))
                face_roi = cv2.equalizeHist(face_roi)
                #label, conf = self.recognizer.predict(face_roi)

                rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

                caras = face_recognition.face_locations(rgb) #encontramos las caras 
                encodings = face_recognition.face_encodings(rgb, caras)

                for (top, right, bottom, lefth), encoding in zip(caras, encodings):
                   distancias = face_recognition.face_distance(self.encodings, encoding) # y comparamos con las que hay en la BD
                   #se basa en distancias como nos enseño lulu, si la distancia es pequeña entonces es esa persona 

                   if len(distancias) > 0:
                       mejor = np.argmin(distancias) #se elige la mejor coincidencia 
                       distancia = distancias[mejor]
                       print(f"Distancia: {distancia:.2f}")#para debbugear

                       if distancia < 0.5: #si se cumple con esta distancia entonces la perosona esta en la BD 
                           nombre = self.nombres[mejor]
                           #self.ultimo_resultado = nombre
                           usuario = self.buscar_usuario_por_nombre(nombre)
                           self.ultimo_resultado = usuario #guardamos el resultado 
                           print(f"[] PERMITIDO -- {nombre}")
                       else:
                           self.ultimo_resultado = "denegado"
                           print("[] DENEGADO -- desconocido")
                           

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
        cv2.imshow("Cara en vivo", face_roi)


if __name__ == "__main__":
    SistemaAcceso().start()